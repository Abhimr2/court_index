import json

import numpy as np
import pandas as pd
import pytest

from feature_engineering import FEATURE_COLUMNS
from phase6_statistical import _prior_scale, fit_historical_models
from statistical_inference import load_bundle, predict_priors
from utils import load_cached_dataset, sha256_file


GRIDS = {
    "ridge": {"regressor__alpha": [0.1, 100]},
    "tree": {"regressor__min_samples_leaf": [5]},
    "lgbm": {"regressor__n_estimators": [5]},
}
TEST = "2024-25"


@pytest.fixture
def history():
    rng = np.random.default_rng(42)
    snapshots, targets, dates = {}, {}, {}
    ids = np.arange(1, 51)
    for year in range(2020, 2025):
        season = f"{year}-{(year + 1) % 100:02d}"
        start, end = pd.Timestamp(year, 10, 1), pd.Timestamp(year + 1, 4, 15)
        dates[season] = start, end
        frame = pd.DataFrame(rng.normal(size=(len(ids), len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        snapshots[season] = frame.assign(
            player_id=ids, season=season, season_type="Regular Season", is_synthetic=True,
            observation_start_date=start, observation_date=end, minutes=ids * 45, deflections_per_36=np.nan,
        ).sample(frac=1, random_state=year)
        targets[season] = pd.DataFrame({
            "player_id": ids[:-1], "offensive_rapm": rng.normal(size=len(ids) - 1),
            "defensive_rapm": rng.normal(size=len(ids) - 1),
            "offensive_possessions": ids[:-1] * 80, "defensive_possessions": ids[:-1] * 90,
            "is_synthetic": True,
        })
    return snapshots, targets, dates


def _run(history, path):
    return fit_historical_models(*history, test_season=TEST, output_dir=path, synthetic=True, grids=GRIDS)


def test_walk_forward_keeps_full_roster_and_reloads(history, tmp_path):
    forecasts, scales, report = _run(history, tmp_path)
    assert set(forecasts) == {"2023-24", TEST}
    assert scales["2023-24"] is None
    assert scales[TEST]["missing_std"] > scales[TEST]["offensive_std"] > 0
    assert len(forecasts[TEST]) == 50
    meta = report["origins"][TEST]
    assert meta["scored_rows"] == 43
    assert meta["validation_target_season"] == "2023-24"
    assert meta["training_target_seasons"] == ["2021-22", "2022-23"]
    assert meta["prior_scale"]["target_seasons"] == ["2023-24"]
    assert set(meta["metrics"]) == {"mean", "ridge", "tree", "lgbm", "selected"}
    assert meta["metrics"]["selected"]["combined"]["rows"] == 43
    assert report["pooled_development"]["ridge"]["offense"]["rows"] == 43
    assert sum(x["mean"]["defense"]["rows"] for x in meta["strata"]["observation_minutes"].values()) == 43
    folder = tmp_path / "synthetic" / TEST
    assert not (tmp_path / "real").exists()
    assert len(meta["searches"]) == 6
    for candidate in meta["searches"].values():
        assert sha256_file(folder / candidate["path"]) == candidate["sha256"]
    with pytest.raises(ValueError, match="provenance"):
        load_bundle(folder)
    scores = load_cached_dataset(folder / "player_errors.parquet")
    assert set(scores["player_id"]) == set(range(7, 50))
    assert np.isclose(scales[TEST]["offensive_std"],
                      report["pooled_development"]["selected"]["offense"]["rmse"])
    for side in ["offense", "defense"]:
        winner = meta["models"][side]["model_type"]
        assert meta["searches"][f"{winner}_{side}"]["validation_mae"] == min(
            meta["searches"][f"{family}_{side}"]["validation_mae"] for family in GRIDS
        )
    pd.testing.assert_frame_equal(predict_priors(history[0]["2023-24"], folder, synthetic=True), forecasts[TEST])
    json.dumps(report, allow_nan=False)


def test_no_test_labels_needed_for_model_or_scale(history, tmp_path):
    forecasts, scales, _ = _run(history, tmp_path / "scored")
    history[1].pop(TEST)
    other, other_scales, report = _run(history, tmp_path / "blind")
    assert "metrics" not in report["origins"][TEST]
    pd.testing.assert_frame_equal(forecasts[TEST], other[TEST])
    assert scales == other_scales


def test_reject_leakage_missing_history_and_mixed_provenance(history, tmp_path):
    snapshots, labels, dates = history
    with pytest.raises(ValueError, match="provenance"):
        fit_historical_models(*history, test_season=TEST, output_dir=tmp_path)
    with pytest.raises(ValueError, match="Insufficient"):
        _run((snapshots, {TEST: labels[TEST]}, dates), tmp_path)
    labels["2021-22"].loc[0, "is_synthetic"] = False
    with pytest.raises(ValueError, match="provenance"):
        _run(history, tmp_path)
    dates[TEST] = dates["2023-24"][1], dates[TEST][1]
    with pytest.raises(ValueError, match="disjoint"):
        _run(history, tmp_path)
    with pytest.raises(ValueError, match="unavailable"):
        _prior_scale([pd.DataFrame({"target_end_date": [dates[TEST][1]]})], dates[TEST][1], True)
