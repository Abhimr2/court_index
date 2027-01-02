import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.stats import pearsonr, spearmanr

import evaluation
from ablation_testing import calculate_ablation_effects
from lineup_collection import PLAYER_COLUMNS
from lineup_predictions import evaluate_lineup_predictions, predict_expected_points, predict_matchup
from phase6_metrics import evaluate_forecasts
from uncertainty_calibration import (
    calculate_coverage, calculate_prediction_intervals, calculate_predictive_variance,
    calculate_standardized_residuals, evaluate_calibration,
)


def _game(number=0):
    rows = []
    for i, (count, points, estimate) in enumerate([(1, 2, 140.), (3, 0, 40.), (2, 3, 145.)]):
        team = 1 if i < 2 else 2
        a, b = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
        lineup = [a + b, a[::-1] + b, b + a][i]
        rows.append({
            "season": "2024-25", "game_id": f"{number:010d}", "observation_id": f"p{i}",
            "game_date": pd.Timestamp("2024-10-31") + pd.Timedelta(days=number),
            "offensive_team_id": team, "defensive_team_id": 3 - team,
            **dict(zip(PLAYER_COLUMNS, lineup, strict=True)), "points": points, "possessions": count,
            "baseline": 100., "full": estimate + number, "full_variance": 100.,
            "no_aging": estimate + 15., "prior_minutes": [np.nan, 1200, 1800][i],
            "prior_possessions": 1000, "is_synthetic": True,
        })
    return pd.DataFrame(rows)


def test_evaluation_metrics_equal_replicated_frequency_weights():
    true = np.array([1., 1., 4., 2.])
    pred = np.array([3., 2., 2., 0.])
    weights = np.array([1, 3, 2, 4])
    scores = evaluation.evaluate_predictions(true, pred, weights)
    y, fitted = np.repeat(true, weights), np.repeat(pred, weights)
    assert scores == pytest.approx({
        "mae": np.abs(y - fitted).mean(), "rmse": np.mean((y - fitted)**2)**.5,
        "r2": 1 - np.mean((y - fitted)**2) / y.var(),
        "pearson": pearsonr(y, fitted).statistic, "spearman": spearmanr(y, fitted).statistic,
    })


def test_chronological_splits_remove_target_and_never_mix_game_dates():
    frame = pd.concat([_game(i) for i in range(6)]).sample(frac=1, random_state=42)

    def forecast(train, future):
        assert train.game_date.max() < future.game_date.min()
        assert "points" not in future
        return evaluation.mean_baseline(train, future, "points")

    result = evaluation.walk_forward_validate(frame, forecast, "points", "game_date", 2, 2)
    assert result.validation_size.tolist() == [6, 6]
    with pytest.raises(ValueError):
        evaluation.create_walk_forward_splits(frame, "game_date", initial_train_days=.1)


def test_lineup_and_team_efficiencies_align_all_slots_and_use_possession_weights():
    report = evaluate_forecasts(_game(), ["baseline", "full", "no_aging"], ablations=["no_aging"])
    assert report["pooled"]["full"]["mae"] == pytest.approx((60 + 3*40 + 2*5) / 6)
    for name in ("lineup_offense", "lineup_defense"):
        assert report[name]["full"]["rows"] == 2
        assert report[name]["full"]["mae"] == pytest.approx((4*15 + 2*5) / 6)
    for metrics in (report["lineup_net"], report["team_game"]["net"]):
        assert metrics["full"]["mae"] == pytest.approx(20)
        assert metrics["full"]["possessions"] == pytest.approx(2 * (2*4*2) / 6)
    assert "unknown" in report["by_minutes"]
    assert len(report["by_exposure"]) == 1
    assert report["pooled"]["baseline"]["pearson"] is None
    assert report["ablations"][0]["mae_change"] == pytest.approx(
        report["pooled"]["no_aging"]["mae"] - report["pooled"]["full"]["mae"]
    )
    assert len(report["calibration"]["full"]["levels"]) == 5
    json.dumps(report, allow_nan=False)


def test_aggregated_noninteger_baseline_remains_constant():
    data = pd.concat([_game(i) for i in range(4)]).assign(baseline=111.46040819972309)
    data.loc[data.game_id == "0000000001", "possessions"] = 7
    report = evaluate_forecasts(data, ["baseline", "full"])
    for row in (report["lineup_offense"], report["team_game"]["net"]):
        assert row["baseline"]["pearson"] is None
        assert row["baseline"]["spearman"] is None


def test_one_sided_smoke_experiment_has_no_unsupported_net_or_calibration():
    result = evaluate_forecasts(_game().head(1).assign(traditional=200.), ["baseline", "traditional"])
    assert result["lineup_net"] == {} and result["team_game"]["net"] == {}
    assert result["pooled"]["traditional"]["r2"] is None
    assert result["calibration"] == {} and result["ablations"] == []
    assert "skipped" in result["bootstrap"]
    json.dumps(result, allow_nan=False)


def test_bootstrap_pairs_whole_games_including_all_scoring_rows():
    frame = pd.concat([_game(i) for i in range(12)], ignore_index=True)
    frame["no_aging"] = frame["full"]
    kwargs = dict(models=["baseline", "full", "no_aging"], ablations=["no_aging"], seed=7,
                  bootstrap_samples=89)
    a = evaluate_forecasts(frame, **kwargs)
    b = evaluate_forecasts(frame.sample(frac=1, random_state=1), **kwargs)
    assert a["bootstrap"] == b["bootstrap"]
    assert a["bootstrap"]["games"] == 12
    assert a["bootstrap"]["ablation_minus_full"]["no_aging"]["rmse_delta_95"] == [0., 0.]
    assert len(a["by_window"]) == 2 and len(a["by_season"]) == 1


def test_zero_reference_retains_absolute_error_and_undefined_percentages():
    frame = _game()
    frame["baseline"] = frame["full"] = frame["points"] * 100 / frame["possessions"]
    report = evaluate_forecasts(frame, ["baseline", "full", "no_aging"], ablations=["no_aging"])
    assert report["pooled"]["no_aging"]["mae_improvement_pct"] is None
    assert report["ablations"][0]["rmse_change_pct"] is None
    assert report["ablations"][0]["rmse_change"] > 0
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="unique"):
        calculate_ablation_effects(pd.DataFrame({
            "model": ["Full Model", "X", "X"], "mae": [2, 3, 4], "rmse": [2, 3, 4], "r2": [0, 1, 0],
        }))


@pytest.mark.parametrize("column,bad", [
    ("game_date", "2024-11-11"), ("full", np.inf), ("full_variance", -1),
    ("observation_id", "p1"), ("offensive_team_id", 2), ("is_synthetic", False),
    ("possessions", 0), ("off_player_1", 2), ("prior_minutes", -1),
])
def test_unsafe_forecasts_are_rejected(column, bad):
    frame = _game()
    frame.loc[0, column] = bad
    with pytest.raises(ValueError):
        evaluate_forecasts(frame, ["baseline", "full"])


def test_cross_role_signs_expected_points_and_matchup_weights():
    ratings = pd.DataFrame({
        "player_id": np.arange(1, 11), "offensive_rapm": [3.] + [0.]*9,
        "defensive_rapm": [1.] + [0.]*4 + [4.] + [0.]*4,
    })
    a, b = list(range(1, 6)), list(range(6, 11))
    result = predict_matchup(ratings, a, b, league_average=100.)
    assert result["team_a_offensive_rating"] == result["team_a_defensive_rating"] == 99
    assert predict_expected_points(99, 50) == 49.5
    with pytest.raises(ValueError):
        predict_matchup(ratings, a, [1, 7, 8, 9, 10])
    with pytest.raises(ValueError):
        predict_matchup(ratings, a, [6, 7, 8, 9, 11])
    with pytest.raises(ValueError):
        predict_expected_points(np.nan, 1)
    matchups = pd.DataFrame({"lineup_a": [a, a], "lineup_b": [b, b],
                             "actual_net_rating": [1, -3], "possessions": [3, 1]})
    _, scores = evaluate_lineup_predictions(ratings, matchups, 100.)
    assert scores["mae"] == pytest.approx(1.5)


def test_sparse_predictive_variance_retains_covariance_and_scales_noise():
    design = np.tile([[1., 1.], [1., -1.]], (260, 1))
    covariance = np.array([[2., .5], [.5, 3.]])
    weights = np.tile([2., 4.], 260)
    for x in (design, csr_matrix(design)):
        variance = calculate_predictive_variance(x, covariance, 8., weights=weights)
        np.testing.assert_allclose(variance, np.tile([10., 6.], 260))
    with pytest.raises(ValueError):
        calculate_predictive_variance([1., 1.], [[1., 2.], [0., 1.]], 1.)


def test_calibration_decouples_signed_coverage_from_absolute_error():
    table, summary = evaluate_calibration([0, 3], [0, 0], [1, 1], weights=[3, 1])
    np.testing.assert_allclose(table.empirical_coverage, .75)
    np.testing.assert_allclose(table.calibration_error, np.abs(table.signed_error))
    assert summary["mean_standardized_residual"] == pytest.approx(.75)
    assert summary["std_standardized_residual"] == pytest.approx(np.std([0., 0., 0., 3.]))
    with pytest.raises(ValueError):
        calculate_prediction_intervals([np.nan], [1])
    with pytest.raises(ValueError):
        calculate_coverage([0], [1], [-1])
    with pytest.raises(ValueError):
        calculate_standardized_residuals([1], [1], [0])


def test_original_phase6_examples_and_import_safety(tmp_path):
    root = Path(evaluation.__file__).parent
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    script = (
        "import evaluation, ablation_testing, lineup_predictions, uncertainty_calibration\n"
        "import runpy\n"
        "for module in (evaluation, ablation_testing, lineup_predictions, uncertainty_calibration):\n"
        "    runpy.run_path(module.__file__, run_name='__main__')\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], text=True, check=True,
                            capture_output=True, cwd=tmp_path, env=env)
    assert "All ablation assertions passed" in result.stdout
    assert "All matchup assertions passed" in result.stdout
    assert "All calibration assertions passed" in result.stdout
    assert not list(tmp_path.iterdir())
