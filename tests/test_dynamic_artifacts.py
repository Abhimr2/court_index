import numpy as np
import pandas as pd
import pytest

from bayesian_rapm import build_bayesian_ratings
from bayesian_ratings import center_posterior
from dynamic_artifacts import MODEL_VERSION, load_checkpoint, report_state, save_checkpoint
from rating_engine import impact_to_overall
from utils import read_metadata, write_metadata


def _summary(state):
    return build_bayesian_ratings(
        state["player_index"], state["mean"], state["covariance"],
    ).assign(date=state["date"])


@pytest.fixture
def state():
    generator = np.random.default_rng(44)
    matrix = generator.normal(size=(6, 6))
    return {
        "mean": np.array([12., 3., -10., 1., 1., -1.]),
        "covariance": matrix.T @ matrix, "intercept": 109.5, "player_index": {101: 2, 38: 0, 53: 1},
        "exposure": np.array([500., 1500., 0., 600., 1200., 200.]),
        "date": pd.Timestamp("2024-11-12"), "phase4_cutoff": "2024-11-12",
        "processed_ids": frozenset({"game-1:pos-001", "game-1:pos-002"}),
        "last_played_dates": {38: pd.Timestamp("2024-11-11"), 53: pd.Timestamp("2024-11-12")},
        "model_version": MODEL_VERSION, "is_synthetic": True,
        "dataset_provenance": "synthetic", "season": "2024-25",
    }


def test_ranked_snapshot_has_projected_uncertainty_and_preserves_raw_coordinates(state):
    original = state["mean"].copy(), state["covariance"].copy()
    records = report_state(state, _summary)
    assert records["rank"].tolist() == [1, 2, 3]
    assert records["total_rapm"].is_monotonic_decreasing
    ordered = records.sort_values("player_index")
    centered, cov, intercept = center_posterior(*original, state["intercept"], state["exposure"])
    np.testing.assert_allclose(ordered["offensive_rapm"], centered[:3])
    np.testing.assert_allclose(ordered["defensive_rapm"], centered[3:])
    np.testing.assert_allclose(ordered["scoring_intercept"], intercept)
    np.testing.assert_allclose(ordered["total_std"] ** 2,
                               np.diag(cov)[:3] + np.diag(cov)[3:] + 2 * np.diag(cov, 3))
    np.testing.assert_array_equal(ordered["overall_rating"], ordered["total_rapm"].map(impact_to_overall))
    assert ordered["sample_quality"].tolist() == ["standard", "standard", "insufficient_data"]
    np.testing.assert_array_equal(ordered["total_possessions"], [1100., 2700., 200.])
    assert ordered["observation_date"].eq("2024-11-12").all()
    assert ordered["is_synthetic"].all()
    np.testing.assert_array_equal(state["mean"], original[0])
    np.testing.assert_array_equal(state["covariance"], original[1])
    assert state["intercept"] == 109.5


def test_save_restore_exact_state_with_appearance_gaps_and_complete_ids(tmp_path, state):
    final = {
        **state, "date": pd.Timestamp("2024-11-13"), "mean": state["mean"] + .5,
        "processed_ids": state["processed_ids"] | {"game-2:pos-001"},
    }
    history = pd.concat([report_state(s, _summary) for s in (state, final)], ignore_index=True)
    config = {"noise_variance": 6500, "aging_strength": 0.5}
    path = save_checkpoint(tmp_path, final, history, {"run_id": "segment-1", "config": config})
    assert path == tmp_path / "synthetic" / "segment-1"
    restored, records, metadata = load_checkpoint(path, synthetic=True)
    assert metadata["config"] == config and metadata["processed_count"] == 3
    assert metadata["player_ids"] == [38, 53, 101]
    assert metadata["observation_date"] == "2024-11-13"
    pd.testing.assert_frame_equal(records, history)
    for key, value in final.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(restored[key], value)
        else:
            assert restored[key] == value
    with pytest.raises(ValueError, match="already exists"):
        save_checkpoint(tmp_path, final, history, {"run_id": "segment-1"})
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoint(path)


@pytest.mark.parametrize("filename", ["state.npz", "history.parquet", "history.metadata.json"])
def test_checkpoint_rejects_modified_content(tmp_path, state, filename):
    path = save_checkpoint(tmp_path, state, report_state(state, _summary), {})
    with (path / filename).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_checkpoint(path, synthetic=True)


@pytest.mark.parametrize("field,changed", [
    ("model_version", "unknown"), ("coefficient_order", ["defense", "offense"]),
    ("player_ids", [38, 101, 53]), ("processed_count", 1), ("season", "2025-26"),
])
def test_checkpoint_rejects_mismatched_manifest(tmp_path, state, field, changed):
    path = save_checkpoint(tmp_path, state, report_state(state, _summary), {})
    manifest = path / "metadata.json"
    write_metadata(manifest, {**read_metadata(manifest), field: changed})
    with pytest.raises(ValueError):
        load_checkpoint(path, synthetic=True)


def test_relabeling_manifest_does_not_make_synthetic_checkpoint_real(tmp_path, state):
    path = save_checkpoint(tmp_path, state, report_state(state, _summary), {})
    manifest = path / "metadata.json"
    write_metadata(manifest, {**read_metadata(manifest), "is_synthetic": False, "dataset_provenance": "real"})
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoint(path)


@pytest.mark.parametrize("change", ["roster", "future", "history", "provenance", "path", "duplicate"])
def test_reject_invalid_checkpoint_before_publication(tmp_path, state, change):
    history = report_state(state, _summary)
    meta = {"run_id": "failed"}
    if change == "roster":
        state["last_played_dates"][1000] = state["date"]
    if change == "future":
        state["last_played_dates"][38] = state["date"] + pd.Timedelta(days=1)
    if change == "history":
        history.loc[0, "offensive_rapm"] += 1
    if change == "provenance":
        history["is_synthetic"] = False
    if change == "path":
        meta["run_id"] = "../real"
    if change == "duplicate":
        history = pd.concat([history, history], ignore_index=True)
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path, state, history, meta)
    assert not list(tmp_path.rglob("metadata.json"))
