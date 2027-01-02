from numbers import Integral

import numpy as np
import pandas as pd

from ablation_testing import calculate_ablation_effects, summarize_ablation_results
from evaluation import calculate_improvement, evaluate_predictions
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import _lineup_array, build_sample_weights, build_target_vector
from uncertainty_calibration import evaluate_calibration


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _scores(rows, models, baseline):
    if rows.empty:
        return {}
    w = rows["_weight"].to_numpy(dtype=float)
    y = rows["_rate"].to_numpy(dtype=float)
    metrics = pd.DataFrame([
        {"model": model, "rows": len(y), "possessions": float(w.sum()),
         **evaluate_predictions(y, rows[model], weights=w)}
        for model in models
    ])
    if metrics.loc[metrics.model.eq(baseline), "rmse"].iloc[0] == 0:
        metrics["mae_improvement_pct"] = metrics["rmse_improvement_pct"] = np.nan
    else:
        metrics = calculate_improvement(metrics, baseline)
    return metrics.set_index("model").to_dict("index")


def _groups(rows, key, models, baseline):
    return {str(label): _scores(part, models, baseline)
            for label, part in rows.groupby(key, observed=True, sort=True)}


def _buckets(rows, column, cutoffs, models, baseline):
    if column not in rows:
        return {}
    values = rows[column].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f"Invalid exposure in {column}.")
    labels = pd.cut(values, [0, *cutoffs, np.inf], right=False)
    return _groups(rows, pd.Series(labels, index=rows.index).astype("string").fillna("unknown"), models, baseline)


def _aggregate(rows, models, team, slots=None):
    # Aggregate rate predictions into expected points and divide by each group's exposure.
    keys = rows[["season", "game_id", team]].rename(columns={team: "team"})
    if slots is not None:
        keys[[f"player_{i}" for i in range(5)]] = np.sort(slots, axis=1)
    columns = ["_rate", *models]
    totals = rows[columns].mul(rows["_weight"], axis=0)
    totals["_weight"] = rows["_weight"]
    groups = totals.groupby([keys[k] for k in keys], sort=False).sum()
    groups[columns] = groups[columns].div(groups["_weight"], axis=0)
    # Preserve constants exactly so rounding during aggregation cannot create artificial ranks.
    for column in columns:
        if rows[column].nunique() == 1:
            groups[column] = float(rows[column].iloc[0])
    return groups


def _net(offense, defense):
    # A net rating requires a unit to have appeared on both sides of the ball.
    off, allowed = offense.align(defense, join="inner", axis=0)
    net = off - allowed
    net["_weight"] = 2 / (1 / off["_weight"] + 1 / allowed["_weight"])
    return net


def _paired_bootstrap(rows, models, baseline, full, ablations, seed, samples):
    if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 0:
        raise ValueError("Bootstrap sample count must be a nonnegative integer.")
    groups = rows.groupby(["season", "game_id"], sort=True).ngroup().to_numpy()
    games = int(groups.max()) + 1
    report = {"games": games, "samples": int(samples), "seed": int(seed)}
    if samples == 0 or games < 10:
        report["skipped"] = "Disabled" if samples == 0 else "Fewer than ten independent game blocks."
        return report
    w = rows["_weight"].to_numpy()
    totals = [np.bincount(groups, weights=w)]
    for model in models:
        errors = (rows[model] - rows["_rate"]).to_numpy(dtype=float)
        totals.extend(np.bincount(groups, weights=w * loss) for loss in (abs(errors), errors**2))
    totals = np.column_stack(totals)
    # Each replicate uses exactly the same sampled games for every candidate.
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, samples, 64):
        counts = rng.multinomial(games, np.full(games, 1 / games), size=min(64, samples - start))
        replicate = counts @ totals
        errors = replicate[:, 1:] / replicate[:, :1]
        errors[:, 1::2] = np.sqrt(errors[:, 1::2])
        draws.append(errors)
    draws = np.vstack(draws).reshape(samples, len(models), 2)

    def intervals(reference, candidates):
        ref = draws[:, models.index(reference)]
        result = {}
        for name in candidates:
            if name == reference:
                continue
            delta = draws[:, models.index(name)] - ref
            bounds = np.quantile(delta, [.025, .975], axis=0)
            result[name] = {"mae_delta_95": bounds[:, 0].tolist(), "rmse_delta_95": bounds[:, 1].tolist()}
        return result

    report["model_minus_baseline"] = intervals(baseline, models)
    if full in models and ablations:
        report["ablation_minus_full"] = intervals(full, ablations)
    return report


def evaluate_forecasts(frame, models, *, baseline="baseline", full="full", ablations=(),
                       seed=42, bootstrap_samples=500):
    models, ablations = list(models), list(ablations)
    if frame.empty or not frame.columns.is_unique or len(set(models)) != len(models) or baseline not in models:
        raise ValueError("Expected nonempty aligned forecasts and one named baseline.")
    ids = [key for key in ("observation_id", "possession_id") if key in frame]
    required = ["season", "game_id", "game_date", "offensive_team_id", "defensive_team_id",
                *ids, *models, "points", "possessions", *PLAYER_COLUMNS]
    missing = sorted(set(required) - set(frame))
    if missing or not ids:
        raise ValueError(f"Require observation or possession IDs and all forecast inputs. Missing {missing}.")
    rows = frame.reset_index(drop=True).copy()
    if rows[required].isna().any().any() or any(
            rows.duplicated(["season", "game_id", key]).any() for key in ids):
        raise ValueError("Missing inputs or duplicate observations.")
    rows["game_date"] = pd.to_datetime(rows["game_date"], errors="coerce")
    if (rows["game_date"].isna().any() or rows["game_date"].dt.tz is not None
            or rows.groupby(["season", "game_id"]).game_date.nunique().gt(1).any()):
        raise ValueError("Each game requires one valid calendar date.")
    if "is_synthetic" in rows and (not pd.api.types.is_bool_dtype(rows["is_synthetic"])
            or rows["is_synthetic"].isna().any() or rows["is_synthetic"].nunique() != 1):
        raise ValueError("Mixed or invalid forecast provenance.")
    players, valid = _lineup_array(rows)
    if not valid.all() or rows["offensive_team_id"].eq(rows["defensive_team_id"]).any():
        raise ValueError("Each forecast requires two distinct teams and ten distinct players.")
    rows["_weight"] = build_sample_weights(rows)
    rows["_rate"] = build_target_vector(rows)
    for name in models:
        rows[name] = rows[name].astype(float)
    scores = _scores(rows, models, baseline)
    offense = _aggregate(rows, models, "offensive_team_id", players[:, :5])
    defense = _aggregate(rows, models, "defensive_team_id", players[:, 5:])
    team_off = _aggregate(rows, models, "offensive_team_id")
    team_def = _aggregate(rows, models, "defensive_team_id")
    calibration = {}
    for model in models:
        column = f"{model}_variance"
        if column in rows:
            table, summary = evaluate_calibration(
                rows["_rate"], rows[model], rows[column], weights=rows["_weight"],
            )
            calibration[model] = {"levels": table.to_dict("records"), "summary": summary}

    effects = []
    if full in models and ablations:
        if full in ablations or not set(ablations) <= set(models):
            raise ValueError("Ablations must name scored candidates distinct from the full model.")
        table = pd.DataFrame([{"model": name, **scores[name]} for name in [full, *ablations]])
        changes = calculate_ablation_effects(table, reference_model=full)
        effects = summarize_ablation_results(changes, reference_model=full).to_dict("records")
    return _finite({
        "units": "points per 100 possessions",
        "games": rows.groupby(["season", "game_id"]).ngroups,
        "pooled": scores,
        "by_season": _groups(rows, "season", models, baseline),
        "by_window": _groups(rows, rows.game_date.dt.strftime("%Y-%m"), models, baseline),
        "by_exposure": _buckets(rows, "prior_possessions", [500, 1500], models, baseline),
        "by_minutes": _buckets(rows, "prior_minutes", [500, 1500], models, baseline),
        "lineup_offense": _scores(offense, models, baseline),
        "lineup_defense": _scores(defense, models, baseline),
        "lineup_net": _scores(_net(offense, defense), models, baseline),
        "lineup_offense_by_sample_size": _buckets(offense, "_weight", [5, 20], models, baseline),
        "team_game": {
            "task": "conditional on observed rotations and eligible possessions",
            "offense": _scores(team_off, models, baseline),
            "defense": _scores(team_def, models, baseline),
            "net": _scores(_net(team_off, team_def), models, baseline),
        },
        "calibration": calibration,
        "ablations": effects,
        "bootstrap": _paired_bootstrap(rows, models, baseline, full, ablations, seed, bootstrap_samples),
    })
