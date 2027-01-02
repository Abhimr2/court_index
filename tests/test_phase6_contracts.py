from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bayesian_rapm import (
    build_prior_variance, build_prior_vector, calculate_posterior_uncertainty,
    train_weighted_bayesian_rapm,
)
from bayesian_ratings import center_posterior, possession_exposure
from dynamic_model import expand_state, initialize_state, kalman_update, state_to_dataframe
from lineup_collection import PLAYER_COLUMNS
from lineup_predictions import predict_expected_points, predict_matchup
from matrix_builder import build_design_matrix, build_sample_weights, build_target_vector
import phase6_statistical
from uncertainty_calibration import calculate_predictive_variance


def test_phase6_entrypoints_import_offline_without_output_training_or_files(tmp_path):
    root = Path(phase6_statistical.__file__).resolve().parent
    modules = sorted(path.stem for path in root.glob("phase6*.py"))
    script = (
        "import importlib, socket, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from sklearn.pipeline import Pipeline\n"
        "def blocked(*args, **kwargs): raise AssertionError('unexpected work during import')\n"
        "Pipeline.fit = socket.socket.connect = blocked\n"
        "for name in sys.argv[2:]: importlib.import_module(name)\n"
    )
    process = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(root), *modules],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=60,
    )
    assert process.stdout == ""
    assert not list(tmp_path.iterdir())


def test_weighted_bayesian_fit_and_update_match_independent_equations():
    ids = [39, 20, 63, 85, 15, 76, 48, 21, 14, 82]
    index = {player: i for i, player in enumerate(ids[::-1])}
    a, b = ids[:5], ids[5:]
    rows = pd.DataFrame([a + b, b + a, a[:4] + b + a[4:]], columns=PLAYER_COLUMNS)
    rows = rows.assign(points=[11, 9, 17], possessions=[10, 8, 15])
    X = build_design_matrix(rows, index)
    y, w = build_target_vector(rows), build_sample_weights(rows)
    priors = pd.DataFrame({
        "player_id": [a[0], b[0]], "predicted_offensive_rapm": [2., -1.],
        "predicted_defensive_rapm": [np.nan, 3.],
    })
    prior = build_prior_vector(index, priors)
    variance = build_prior_variance(index, priors, offensive_std=1., defensive_std=2., missing_std=5.)
    np.testing.assert_allclose(X @ prior, [-1., -1., 1.])
    assert variance[index[a[0]] + len(ids)] == 25
    assert variance[index[b[0]] + len(ids)] == 4

    noise = 300.
    posterior, intercept = train_weighted_bayesian_rapm(X, y, prior, variance, w, alpha=noise)
    covariance, _, _ = calculate_posterior_uncertainty(X, variance, noise, w, alpha=noise)
    # Independently solve a tiny Gaussian model with an explicit free intercept.
    Z = np.column_stack((np.ones(len(y)), X.toarray()))
    penalty = np.diag(np.r_[0., 1 / variance])
    precision = Z.T @ (w[:, None] * Z) / noise + penalty
    rhs = Z.T @ (w * y) / noise + penalty @ np.r_[0., prior]
    np.testing.assert_allclose(np.r_[intercept, posterior], np.linalg.solve(precision, rhs), atol=1e-9)
    np.testing.assert_allclose(covariance, np.linalg.inv(precision)[1:, 1:], atol=1e-9)

    centered, projected, offset = center_posterior(posterior, covariance, intercept, possession_exposure(X, w))
    state = initialize_state(index, centered, projected, "2020-01-01", intercept=offset)
    lineup = predict_matchup(state_to_dataframe(state), a, b, league_average=offset)
    rate = (X @ posterior)[0] + intercept
    assert lineup["team_a_offensive_rating"] == pytest.approx(rate)
    assert predict_expected_points(rate, 10) == pytest.approx((X @ centered + offset)[0] / 10)

    expanded_index = {**index, 101: len(index)}
    expanded = expand_state(state, expanded_index, entrant_variance=7.)
    next_row = pd.DataFrame([[101, *a[1:], *b]], columns=PLAYER_COLUMNS)
    H = build_design_matrix(next_row, expanded_index)
    old_row = X.toarray()[0]
    old_row[index[a[0]]] = 0
    forecast = offset + old_row @ centered
    innovation_variance = old_row @ projected @ old_row + 7 + noise / 3
    assert calculate_predictive_variance(H, expanded["covariance"], noise, [3])[0] == pytest.approx(
        innovation_variance
    )
    updated = kalman_update(expanded, H, [130.], noise, weights=[3])
    assert updated["mean"][expanded_index[101]] == pytest.approx(7 * (130 - forecast) / innovation_variance)
    assert np.linalg.eigvalsh(updated["covariance"]).min() >= -1e-9
