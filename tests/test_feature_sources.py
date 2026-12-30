import json
from pathlib import Path

import pandas as pd
import pytest

from feature_builder import TARGET_COLUMNS, build_real_snapshot, build_training_dataset, main
from feature_engineering import FEATURE_COLUMNS
from feature_sources import BOX_TOTALS, SEASON_TYPE, load_targets
from synthetic_data import synthetic_periods
from utils import (
    build_metadata, dataset_path, load_cached_dataset, metadata_path, read_metadata,
    save_dataset, sha256_file, write_metadata,
)


def cache(root, name, season, frame, *, layer="processed", request=None, **extra):
    path = dataset_path(
        root, layer, name, season=season, season_type=SEASON_TYPE,
        extension="csv" if name == "player-ratings" else "parquet",
    )
    meta = build_metadata(
        dataset=name, source="fixture", season=season, season_type=SEASON_TYPE,
        request=request, frame=frame,
    )
    return save_dataset(frame, path, metadata={**meta, **extra})


@pytest.fixture
def caches(tmp_path):
    stats = next(synthetic_periods())[0].iloc[:3].copy()
    stats["gp"] = 1
    first = pd.DataFrame({"game_id": ["0021600001"], "game_date": ["2017-04-12"]})
    second = pd.DataFrame({
        "game_id": ["0021700001", "0021700002"], "game_date": ["2017-10-22", "2018-04-12"],
    })
    cache(tmp_path, "game_ids", "2016-17", first)
    index_path = cache(tmp_path, "game_ids", "2017-18", second)
    logs = stats[["player_id", "season", "season_type", *BOX_TOTALS]].merge(first, how="cross")
    cache(tmp_path, "normalized-game-logs", "2016-17", logs)
    cache(tmp_path, "player-stats", "2016-17", stats)
    possessions = second.assign(season="2017-18", season_type=SEASON_TYPE)
    source = cache(tmp_path, "possessions", "2017-18", possessions)
    ratings = pd.DataFrame({
        "player_id": stats["player_id"].tolist(), "season": "2017-18", "season_type": SEASON_TYPE,
        "model_version": "fixture", "run_mode": "descriptive",
        "sample_quality": ["standard", "insufficient_data", "standard"],
        "offensive_rapm": [2.25, 1.5, -0.3], "defensive_rapm": [-0.8, 0.6, 2.4],
    })
    path = cache(tmp_path, "player-ratings", "2017-18", ratings, request={"run_mode": "descriptive"})
    bundle_path = dataset_path(
        tmp_path, "metadata", "rapm-model", extension="json", season="2017-18", season_type=SEASON_TYPE,
    )
    bundle = {
        "season": "2017-18", "season_type": SEASON_TYPE, "model_version": "fixture",
        "run_mode": "descriptive", "descriptive_date_start": "2017-10-22",
        "descriptive_date_end": "2018-04-12", "ratings_sha256": sha256_file(path),
        "coverage": {
            "schedule_sha256": sha256_file(index_path), "indexed_games": 2, "eligible_games": 2,
            "source_sha256": {source.name: sha256_file(source)},
        },
    }
    write_metadata(bundle_path, bundle)
    return stats, logs, possessions, bundle_path


def test_offline_label_import_and_snapshot_are_separate(tmp_path, caches, capsys):
    assert main(["--data-dir", str(tmp_path), "--training-seasons", "2016-17"]) == 0
    path = Path(json.loads(capsys.readouterr().out)["dataset_path"])
    paired = load_cached_dataset(path)
    snapshot, _ = build_real_snapshot(tmp_path, "2016-17")
    assert len(paired) == 2 and len(snapshot) == 3
    assert not set(TARGET_COLUMNS).intersection(snapshot)
    assert not paired["is_synthetic"].any()
    assert paired[list(TARGET_COLUMNS)].values.tolist() == [[2.25, -0.8], [-0.3, 2.4]]
    assert paired["observation_date"].eq(pd.Timestamp("2017-04-12")).all()
    assert paired["target_start_date"].eq(pd.Timestamp("2017-10-22")).all()
    assert paired["target_end_date"].eq(pd.Timestamp("2018-04-12")).all()
    expected = snapshot.iloc[[0, 2]].reset_index(drop=True)
    pd.testing.assert_frame_equal(paired[list(FEATURE_COLUMNS)], expected[list(FEATURE_COLUMNS)])
    audit = read_metadata(metadata_path(path))["provenance"]["season_pairs"][0]
    assert audit["without_eligible_target"] == audit["target"]["excluded_low_sample"] == 1


@pytest.mark.parametrize("field, wrong", [
    ("run_mode", "smoke_test"), ("season", "2016-17"), ("ratings_sha256", "f" * 64),
    ("descriptive_date_start", "2017-04-12"), ("descriptive_date_end", None),
])
def test_wrong_rapm_scope_or_hash_is_rejected(tmp_path, caches, field, wrong):
    path = caches[-1]
    write_metadata(path, {**read_metadata(path), field: wrong})
    with pytest.raises(ValueError):
        load_targets(tmp_path, "2017-18")


@pytest.mark.parametrize("change", [
    {"game_date": "2017-04-12"}, {"season": "2016-17"}, {"points": 2},
])
def test_reject_wrong_period_or_replaced_possession_source(tmp_path, caches, change):
    cache(tmp_path, "possessions", "2017-18", caches[2].assign(**change))
    with pytest.raises(ValueError):
        build_training_dataset(tmp_path, ["2016-17"])


@pytest.mark.parametrize("change", [{"game_date": "2017-10-22"}, {"pts": 9999}])
def test_reject_games_outside_cutoff_and_later_season_totals(tmp_path, caches, change):
    cache(tmp_path, "normalized-game-logs", "2016-17", caches[1].assign(**change))
    with pytest.raises(ValueError):
        build_real_snapshot(tmp_path, "2016-17")


def test_optional_cache_coverage_and_exposure(tmp_path, caches):
    request = {"season": "2016-17", "season_type_all_star": SEASON_TYPE, "per_mode_simple": "Totals"}
    raw = pd.DataFrame({"PLAYER_ID": caches[0]["player_id"], "DRIVES": 9, "GP": 1})
    cache(tmp_path, "drives", "2016-17", raw.iloc[:0], layer="raw",
          request=request, coverage_status="unavailable")
    snapshot, _ = build_real_snapshot(tmp_path, "2016-17")
    assert snapshot["drives_per_36"].isna().all()
    cache(tmp_path, "drives", "2016-17", raw.assign(MIN=12), layer="raw",
          request=request, coverage_status="available")
    snapshot, _ = build_real_snapshot(tmp_path, "2016-17")
    assert snapshot["drives_per_36"].eq(27).all()
    cache(tmp_path, "drives", "2016-17", raw.assign(GP=2), layer="raw",
          request=request, coverage_status="available")
    with pytest.raises(ValueError, match="exposure"):
        build_real_snapshot(tmp_path, "2016-17")
