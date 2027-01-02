import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import phase6
import phase6_collection as collection
from dynamic_artifacts import load_checkpoint
from phase6_data import fit_labels, read_table, store_table
from phase6_experiment import _season_history, prior_variances
from utils import RequestConfig, read_metadata


def test_synthetic_cli_complete_and_reproducible_ablations(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "alpha": 1000., "bootstrap": 25,
        "grids": {"ridge": {"regressor__alpha": [1., 100.]},
                  "tree": {"regressor__max_depth": [3]}, "lgbm": {"regressor__n_estimators": [3]}},
        "dynamic_grid": [{"offensive_process_variance": .002, "defensive_process_variance": .001,
                          "noise_variance": 8000., "aging_strength": .8, "inactivity_strength": .5}],
    }))
    cli = [sys.executable, "-B", str(Path(phase6.__file__).resolve())]
    args = ["--synthetic", "--seed", "19", "--config", str(config)]
    subprocess.run([*cli, "run", *args], cwd=tmp_path, check=True, timeout=120)
    reports = tmp_path / "reports/phase6/synthetic"
    models = tmp_path / "models/phase6"
    test = read_metadata(reports / "test.json")
    chosen = read_metadata(models / "synthetic/selection.json")
    val = read_metadata(reports / "validation.json")
    assert chosen["selected"] == min(val["pooled"], key=lambda k: val["pooled"][k]["rmse"])
    assert test["test"] == "2022-23" and test["validation"] == "2021-22"
    assert test["games"] == 60 and test["player_test"]["scored_rows"] > 0
    assert all(model["rows"] == 12000 for model in test["pooled"].values())
    assert len(test["ablations"]) == 5 and len(test["calibration"]["full"]["levels"]) == 5
    assert not (reports.parent / "real").exists()
    before = read_metadata(reports / "ablations.json")
    subprocess.run([*cli, "ablate", *args], cwd=tmp_path, check=True, timeout=60)
    assert before == read_metadata(reports / "ablations.json")
    paths = read_metadata(reports / "ratings.json")
    table = pd.read_csv(paths["latest"])
    assert table.is_synthetic.all() and table.player_id.min() >= 90_000_000
    assert table.overall_rating.between(40, 99).all()
    assert table.loc[table.is_provisional, "overall_rank"].isna().all()
    checkpoint = test["checkpoints"][test["test"]]
    with pytest.raises(ValueError, match="provenance"):
        load_checkpoint(checkpoint)
    assert len(load_checkpoint(checkpoint, synthetic=True)[0]["processed_ids"]) == 24000
    report = read_metadata(models / "statistical/synthetic/statistical_report.json")
    assert "metrics" not in report["origins"][test["test"]]
    a, b = [pd.read_parquet(tmp_path / "data/processed/phase6/synthetic" / s / "possessions.parquet")
            for s in ("2021-22", "2022-23")]
    assert set(a.game_id).isdisjoint(b.game_id)
    assert abs(a.points.corr(b.points)) < .10
    assert fit_labels(b, 1000)[0].label_defensive_variance.gt(0).all()


@pytest.mark.parametrize("args", [
    ["run"], ["collect", "--synthetic"], ["train", "--real", "--synthetic"],
    ["train", "--real", "--start-season", "2024-25"],
    ["run", "--synthetic", "--end-season", "2025-26"],
    ["prepare", "--synthetic", "--seed", "-1"],
    ["prepare", "--real", "--test-season", "2023-24"],
])
def test_bad_cli_scope_fails_before_work(args, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        phase6.main(args)
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_real_mode_never_creates_fictional_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        phase6.main(["run", "--real"])
    assert "game_ids" in capsys.readouterr().err
    assert not (tmp_path / "data/processed/phase6/synthetic").exists()


def test_archive_reuses_verified_bytes_and_recovers_from_corrupt_cache(tmp_path, monkeypatch):
    frame = pd.DataFrame({"game_id": ["0022400001"], "season": [2025], "period": [1]})
    payload = frame.to_parquet()
    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield payload

    def request(url, **kwargs):
        calls.append(url)
        assert kwargs["timeout"] == 10
        return Response()

    monkeypatch.setattr(collection.requests, "get", request)
    def get():
        return collection.collect_archive(tmp_path, "2024-25", "pbp",
                                          config=RequestConfig(timeout=10, min_interval=0))

    path = get()
    assert get() == path and len(calls) == 1
    path.write_bytes(b"invalid")
    assert get().read_bytes() == payload and len(calls) == 2
    assert calls[0].endswith("nba_play_by_play_2025.parquet")


def test_prepared_integrity_and_scope(tmp_path):
    table = pd.DataFrame({"is_synthetic": [False]})
    path = tmp_path / "processed/features.parquet"
    digest = store_table(table, path, "real")
    assert read_table(path, "real", digest).equals(table)
    with pytest.raises(ValueError):
        read_table(path, "synthetic")
    with pytest.raises(ValueError):
        read_table(path, "real", "wrong")


def test_profile_joins_only_past_games_and_resets_exposure():
    history = pd.DataFrame({
        "player_id": [7, 7, 7], "date": pd.to_datetime(["2024-04-01", "2024-11-01", "2025-03-01"]),
        "offensive_possessions": [800, 900, 1340], "defensive_possessions": [820, 945, 1440],
    })
    logs = pd.DataFrame({"game_id": ["a", "b"], "player_id": [7, 7], "player_name": ["one", "one"],
                         "game_date": pd.to_datetime(["2024-10-29", "2025-02-28"]),
                         "team_abbreviation": ["BOS", "DEN"], "min": [20., 30.]})
    result = _season_history(history, logs)
    assert result.team.tolist() == ["BOS", "DEN"]
    assert result.minutes_played.tolist() == [20., 50.]
    assert result.games_played.tolist() == [1, 2]
    assert result.offensive_possessions.tolist() == [100, 540]


def test_prior_variance_respects_role_order_missing_players_and_exposure():
    index = {2: 1, 3: 0, 9: 2}
    priors = pd.DataFrame({"player_id": [2, 3], "predicted_offensive_rapm": [1., 2.],
                           "predicted_defensive_rapm": [0., 0.]})
    observed = pd.DataFrame({"player_id": [2, 3], "minutes": [200, 2000]})
    calibration = {"scales": {"offensive_std": 1., "defensive_std": 2., "missing_std": 5.},
                   "previous_minutes_bands": [{"variance_ratio": [1., 2.]},
                                              {"variance_ratio": [3., 4.]}, {"variance_ratio": [5., 6.]}]}
    assert np.array_equal(prior_variances(index, priors, observed, calibration), [5, 1, 25, 24, 8, 25])
    assert np.array_equal(prior_variances(index, priors, observed, calibration, common=True), [1, 1, 1, 4, 4, 4])


def test_real_ledger_and_ratings_if_cached():
    root = Path("reports/phase6/real")
    if not (root / "ratings.json").is_file():
        pytest.skip("Optional Phase 6 historical run absent")
    test = read_metadata(root / "test.json")
    paths = read_metadata(root / "ratings.json")
    assert paths["manifest"] == test["manifest"]
    frame = read_table(root / "test.parquet", "real", test["ledger_sha256"])
    assert frame.season.eq(test["test"]).all() and frame.game_id.nunique() == test["games"]
    assert not frame.duplicated(["game_id", "observation_id"]).any()
    y = 100 * frame.points.to_numpy(float) / frame.possessions.to_numpy(float)
    for name, metrics in test["pooled"].items():
        errors = y - frame[name].to_numpy(float)
        assert np.sqrt(np.average(errors**2, weights=frame.possessions)) == pytest.approx(metrics["rmse"])
    ratings = pd.read_parquet(paths["parquet"])
    assert not ratings.is_synthetic.any() and not ratings.duplicated(["rating_date", "player_id"]).any()
    assert ratings.overall_rank.isna().eq(ratings.is_provisional).all()
    assert ratings.rating_lower_bound.le(ratings.overall_rating).all()
    assert ratings.rating_upper_bound.ge(ratings.overall_rating).all()
    assert ratings.rating_date.max() >= frame.game_date.max()
    for season, checkpoint in test["checkpoints"].items():
        state, _, meta = load_checkpoint(checkpoint)
        assert meta["season"] == season
        assert meta["experiment"]["manifest"] == paths["manifest"]
        assert np.allclose(state["covariance"], state["covariance"].T)
