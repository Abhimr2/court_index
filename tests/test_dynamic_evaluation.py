import numpy as np
import pandas as pd
import pytest

import dynamic_evaluation as comparison
from dynamic_model import initialize_state, summarize_scores
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import build_design_matrix


GRID = {
    "offensive_process_variance": [0., .2],
    "defensive_process_variance": [.1],
    "noise_variance": [2., 4.],
    "aging_strength": [0., .5, 1.],
    "inactivity_strength": [0., 1.],
}


def test_each_dynamic_variant_selects_its_own_validation_minimum(monkeypatch):
    initial = initialize_state({31: 0}, [1., 3.], np.eye(2), "2024-01-01", intercept=110.)
    def batch(day, values):
        return {"H": np.array([[1., 0.], [0., -1.]]),
                "date": day, "y": np.array(values), "weights": np.array([1., 3.])}

    development = [batch("2024-01-05", [102, 107])]
    validation = [batch("2024-02-05", [120, 104]), batch("2024-02-15", [113, 109])]
    calls = []
    original = comparison.tune_dynamic_model

    def traced(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(comparison, "tune_dynamic_model", traced)
    chosen, candidates = comparison.select_models(
        initial, development, validation, GRID, birth_dates={31: "2002-01-23"}, entrant_variance=16.,
    )
    assert calls == [validation]
    assert len(candidates) == 24 and set(chosen) == {"dynamic", "aging", "inactivity", "full"}
    for name, (age, inactivity) in comparison.VARIANTS.items():
        eligible = [r for r in candidates if bool(r["aging_strength"]) == age
                    and bool(r["inactivity_strength"]) == inactivity]
        best = min(eligible, key=lambda r: r["rmse"])
        assert chosen[name] == {key: best[key] for key in GRID}
    assert initial["date"] == pd.Timestamp("2024-01-01")
    assert not initial["last_played_dates"]


@pytest.mark.parametrize("axis,values", [
    ("noise_variance", [0]), ("noise_variance", [np.inf]),
    ("offensive_process_variance", [-1]), ("defensive_process_variance", [np.nan]),
    ("aging_strength", [0]), ("inactivity_strength", [.5, 1.]),
    ("aging_strength", [False, 1.]), ("noise_variance", []),
    ("unknown_axis", [0, 1]),
])
def test_invalid_grid_is_rejected_before_search(axis, values):
    with pytest.raises(ValueError):
        comparison.select_models({}, [], [], {**GRID, axis: values}, birth_dates=None, entrant_variance=1.)


@pytest.fixture
def static_fixture():
    rng = np.random.default_rng(5)
    original_ids = np.arange(20, 30)[::-1]
    prior = rng.normal(size=20)
    variances = rng.uniform(.5, 2, size=20)
    order = {pid: i for i, pid in enumerate(original_ids)}
    initial = initialize_state(order, np.full(20, 999.), np.eye(20), "2024-03-01")
    arrays = {"player_ids": original_ids, "prior": prior, "prior_variance": variances}
    meta = {"prior_variance_multiplier": .25, "searches": {
        "traditional": {"alpha": 18.}, "varying": {"alpha": 25.}}}
    fit_ids = [*original_ids, 10]
    test_ids = [*fit_ids, 8]
    evidence = pd.DataFrame([rng.choice(fit_ids, 10, replace=False) for _ in range(90)],
                            columns=PLAYER_COLUMNS)
    evidence["game_date"] = pd.Timestamp("2024-03-10")
    evidence["points"] = rng.integers(0, 4, len(evidence))
    evidence["possessions"] = 1
    current = {pid: i for i, pid in enumerate(test_ids)}
    test = pd.DataFrame([rng.choice(test_ids, 10, replace=False) for _ in range(15)],
                        columns=PLAYER_COLUMNS)
    batch = {"date": "2024-03-11", "H": build_design_matrix(test, current),
             "player_index": current, "y": rng.normal(110, 10, len(test)),
             "weights": rng.uniform(.5, 2, len(test))}
    return evidence, initial, arrays, meta, batch


def test_static_refits_align_both_roles_and_ignore_earlier_test_outcomes(static_fixture):
    evidence, initial, arrays, meta, batch = static_fixture
    earlier = {**batch, "date": "2024-03-12", "y": np.full(len(batch["y"]), 10000.)}
    later = {**batch, "date": "2024-03-13"}
    records = comparison.static_scores(evidence, initial, arrays, meta, [batch, earlier, later],
                                       entrant_variance=4.)
    # Independent augmented normal equations in the test ordering, including an unseen slot.
    X = build_design_matrix(evidence, batch["player_index"]).toarray()
    X = np.column_stack((np.ones(len(X)), X))
    y = evidence["points"].to_numpy() * 100
    expected_prior = np.r_[arrays["prior"][:10], 0., 0., arrays["prior"][10:], 0., 0.]
    scales = np.r_[arrays["prior_variance"][:10], 16., 16., arrays["prior_variance"][10:], 16., 16.]
    for name, alpha, mean, variance in [
        ("traditional", 18., np.zeros(24), np.ones(24)),
        ("bayesian", 25., expected_prior, scales),
    ]:
        penalty = np.diag(np.r_[0., alpha / variance])
        solution = np.linalg.solve(X.T @ X + penalty, X.T @ y + penalty @ np.r_[0., mean])
        residual = batch["y"] - (batch["H"] @ solution[1:] + solution[0])
        scores = summarize_scores([records[name][0]])
        assert scores["mae"] == pytest.approx(np.average(abs(residual), weights=batch["weights"]))
        assert scores["rmse"] == pytest.approx(np.sqrt(np.average(residual**2, weights=batch["weights"])))
        assert summarize_scores([records[name][2]]) == scores


def test_static_refits_require_disjoint_evidence_and_consistent_order(static_fixture):
    evidence, initial, arrays, meta, batch = static_fixture
    with pytest.raises(ValueError, match="strictly"):
        comparison.static_scores(evidence, initial, arrays, meta, [{**batch, "date": "2024-03-10"}],
                                 entrant_variance=4.)
    with pytest.raises(ValueError, match="IDs"):
        comparison.static_scores(evidence, initial, {**arrays, "player_ids": arrays["player_ids"][::-1]},
                                 meta, [batch], entrant_variance=4.)
