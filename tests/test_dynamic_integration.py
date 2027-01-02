import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bayesian_artifacts import load_artifacts, save_artifacts
from bayesian_evaluation import MODEL_VERSION, fit_and_evaluate
from bayesian_inputs import _fictional_snapshot, simulate_possessions
from dynamic_artifacts import load_checkpoint, report_state, save_checkpoint
from dynamic_inputs import _birth_dates, build_batches, initialize_from_phase4, load_dynamic_inputs
from dynamic_model import kalman_predict, state_to_dataframe
from feature_engineering import FEATURE_COLUMNS
from matrix_builder import filter_possessions
import train_dynamic as cli
from utils import build_metadata, read_metadata, save_dataset, write_metadata


GRID = {
    "offensive_process_variance": [.02], "defensive_process_variance": [.01],
    "noise_variance": [7000.], "aging_strength": [0., 1.], "inactivity_strength": [0., 1.],
}


@pytest.fixture(scope="module")
def prior(tmp_path_factory):
    root = tmp_path_factory.mktemp("prior")
    snapshot = _fictional_snapshot("2023-24", 42)
    raw, truth = simulate_possessions(snapshot, "2024-25", seed=42)
    priors = snapshot.assign(
        predicted_offensive_rapm=0., predicted_defensive_rapm=0., target_season="2024-25",
        dataset_provenance="synthetic",
    )
    ratings, arrays, report = fit_and_evaluate(
        filter_possessions(raw), priors, {}, synthetic=True, truth=truth, alpha_grid=[10000],
        season="2024-25", trained_through="2023-04-15",
    )
    return save_artifacts(root, ratings, arrays, {
        "prior": {"feature_columns": list(FEATURE_COLUMNS), "season": "2023-24",
                  "observation_date": "2024-04-15", "snapshot": {"seed": 42}},
        "possession_coverage": {"seed": 42}, "prior_scales": {"missing_std": 4.},
        "season": "2024-25", "season_type": "Regular Season", "model_version": MODEL_VERSION,
        "is_synthetic": True, "dataset_provenance": "synthetic", "run_id": "fixture",
        "note": "Test only", **report,
    })


@pytest.fixture(scope="module")
def data(prior):
    return load_dynamic_inputs(prior, synthetic=True)


def test_phase4_raw_state_and_centered_history_continuity(prior, data):
    ratings, arrays, _ = load_artifacts(prior, synthetic=True)
    initial = data.initial
    np.testing.assert_array_equal(initial["mean"], arrays["raw_posterior"])
    np.testing.assert_array_equal(initial["covariance"], arrays["raw_covariance"])
    assert initial["intercept"] == arrays["raw_intercept"]
    first = report_state(initial, state_to_dataframe)
    for col in ("player_id", "overall_rating", "total_rapm", "offensive_std", "defensive_std",
                "total_std", "total_possessions", "lower_bound", "upper_bound"):
        np.testing.assert_allclose(first[col], ratings[col])
    assert initial["date"] == pd.Timestamp("2024-11-12")
    assert max(initial["last_played_dates"].values()) <= initial["date"]
    seen = set(initial["processed_ids"])
    assert len(seen) == 9600
    for b in data.development + data.validation + data.test:
        assert b["date"] > initial["date"] and seen.isdisjoint(b["observation_ids"])
        assert b["H"].format == "csr" and np.all(b["H"].getnnz(axis=1) == 10)
        seen.update(b["observation_ids"])
    assert len(seen) == 16800
    assert data.evidence.game_date.max() < data.test[0]["date"]
    assert 99_000_002 not in initial["player_index"] and 99_000_002 in data.development[0]["player_index"]
    assert 99_000_003 not in data.validation[-1]["player_index"] and 99_000_003 in data.test[0]["player_index"]


def test_projection_keeps_the_last_evidence_cutoff(data, tmp_path):
    one = kalman_predict(data.initial, "2024-11-15", birth_dates=data.birth_dates)
    two = kalman_predict(one, "2024-11-20", birth_dates=data.birth_dates)
    table = report_state(two, state_to_dataframe)
    assert table["observation_date"].eq("2024-11-12").all()
    assert table["date"].eq(pd.Timestamp("2024-11-20")).all()
    with pytest.raises(ValueError, match="forecast"):
        save_checkpoint(tmp_path, two, table, {})


def test_duplicate_ids_and_phase4_evidence_cannot_reenter(data):
    with pytest.raises(ValueError, match="later"):
        build_batches(data.evidence, data.initial)
    later = data.evidence.loc[data.evidence.game_date > data.initial["date"]]
    with pytest.raises(ValueError, match="Duplicate"):
        build_batches(pd.concat([later, later.iloc[:1]]), data.initial)
    moved = data.evidence.head(3).assign(game_date=pd.Timestamp("2025-01-01"))
    with pytest.raises(ValueError, match="previously processed"):
        build_batches(moved, data.initial)
    past = data.evidence.loc[data.evidence.game_date <= data.initial["date"]].copy()
    past.loc[past.index[0], "points"] += 1
    with pytest.raises(ValueError, match="Replayed"):
        initialize_from_phase4(data.arrays, data.phase4, past)


def test_birth_dates_require_availability_and_real_provenance(tmp_path):
    path = tmp_path / "births.parquet"
    frame = pd.DataFrame({"player_id": [1, 2, 3], "birth_date": ["2000-01-01", "2000-02-01", None],
                          "available_date": ["2024-01-01", "2025-01-01", "2024-01-01"]})
    meta = build_metadata(dataset="player-birth-dates", source="test", frame=frame)
    save_dataset(frame, path, metadata={**meta, "is_synthetic": False})
    cutoff = pd.Timestamp("2024-11-12")
    assert set(_birth_dates(path, cutoff)) == {1}
    assert _birth_dates(None, cutoff) == {}
    save_dataset(frame, path, metadata={**meta, "is_synthetic": False, "dataset_provenance": "synthetic"})
    with pytest.raises(ValueError, match="real"):
        _birth_dates(path, cutoff)


def test_real_mode_cannot_use_synthetic_prior_or_missing_bundle(prior, tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        cli.train_dynamic(phase4_dir=prior, synthetic=False, output_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        cli.train_dynamic(phase4_dir=tmp_path, synthetic=False, output_dir=tmp_path)
    with pytest.raises(ValueError, match="birth dates"):
        load_dynamic_inputs(prior, synthetic=True, birth_dates=tmp_path)
    assert not list(tmp_path.iterdir())


def _command(root, prior, *args):
    out = subprocess.run([
        sys.executable, "-B", cli.__file__, "--synthetic", "--phase4-dir", str(prior),
        "--output-dir", str(root), *map(str, args),
    ], check=True, capture_output=True, cwd=root, text=True)
    return json.loads(out.stdout)


def test_cli_checkpoint_resume_matches_continuous_fit(prior, tmp_path):
    grid = tmp_path / "grid.json"
    write_metadata(grid, GRID)
    part = _command(tmp_path, prior, "--grid", grid, "--stop-after", 2, "--checkpoint-every", 1)
    assert not part["complete"] and part["test_metrics"] == {} and part["processed_count"] == 15200
    assert len(list((tmp_path / "synthetic").glob("*/state.npz"))) == 3
    restored = _command(tmp_path, prior, "--resume", part["checkpoint_dir"])
    whole = cli.train_dynamic(phase4_dir=prior, output_dir=tmp_path, grid=GRID, synthetic=True)
    assert restored["test_metrics"] == whole["test_metrics"]
    assert restored["complete"] and restored["configurations"] == 4
    assert set(restored["test_metrics"]) == {"traditional", "bayesian", "dynamic", "aging", "inactivity", "full"}
    left, lh, lm = load_checkpoint(restored["checkpoint_dir"], synthetic=True)
    right, rh, rm = load_checkpoint(whole["checkpoint_dir"], synthetic=True)
    pd.testing.assert_frame_equal(lh, rh)
    assert lh.shape[0] == 689 and lh.date.nunique() == 19
    assert lh.is_synthetic.all() and lh.overall_rating.between(40, 99).all()
    assert lm["experiment"] == rm["experiment"]
    for field in ("mean", "covariance", "exposure", "intercept"):
        np.testing.assert_array_equal(left[field], right[field])
    for field in ("player_index", "processed_ids", "date", "last_played_dates"):
        assert left[field] == right[field]
    assert len(left["processed_ids"]) == 16800
    assert cli.train_dynamic(phase4_dir=prior, output_dir=tmp_path, synthetic=True,
                             resume=restored["checkpoint_dir"]) == restored
    with pytest.raises(ValueError, match="changed"):
        cli.train_dynamic(phase4_dir=prior, output_dir=tmp_path, synthetic=True,
                          seed=10, resume=part["checkpoint_dir"])
    manifest = Path(part["checkpoint_dir"]) / "metadata.json"
    payload = read_metadata(manifest)
    payload["experiment"]["selected"]["full"]["noise_variance"] = 1.
    write_metadata(manifest, payload)
    with pytest.raises(ValueError, match="metadata"):
        load_checkpoint(part["checkpoint_dir"], synthetic=True)


def test_future_scores_never_change_selection_or_earlier_ratings(data, prior, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dynamic_inputs", lambda *a, **kw: data)
    options = dict(phase4_dir=prior, output_dir=tmp_path, synthetic=True, grid=GRID)
    first = cli.train_dynamic(**options)
    original_test = data.test
    changed = {**original_test[-1], "y": np.zeros_like(original_test[-1]["y"])}
    monkeypatch.setattr(data, "test", [*original_test[:-1], changed])
    second = cli.train_dynamic(**options)
    _, lh, lm = load_checkpoint(first["checkpoint_dir"], synthetic=True)
    _, rh, rm = load_checkpoint(second["checkpoint_dir"], synthetic=True)
    assert first["test_metrics"] != second["test_metrics"]
    assert lm["experiment"]["validation_scores"] == rm["experiment"]["validation_scores"]
    assert first["selected"] == second["selected"]
    pd.testing.assert_frame_equal(lh.loc[lh.date < changed["date"]], rh.loc[rh.date < changed["date"]])
    for name, log in lm["experiment"]["test_records"].items():
        assert log[:-1] == rm["experiment"]["test_records"][name][:-1]


def test_phase5_import_safety(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(Path(cli.__file__).parent)}
    command = (
        "from sklearn.linear_model import Ridge\n"
        "def fail(*a, **kw): raise AssertionError('training on import')\n"
        "Ridge.fit = fail\n"
        "import dynamic_model, dynamic_adjustments, dynamic_artifacts, dynamic_inputs\n"
        "import dynamic_evaluation, train_dynamic, benchmark_dynamic\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", command], cwd=tmp_path, env=env,
                            text=True, capture_output=True, check=True)
    assert not result.stdout and not result.stderr and not list(tmp_path.iterdir())
