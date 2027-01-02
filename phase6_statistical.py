from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bayesian_calibration import estimate_prior_scales
from evaluation import evaluate_predictions
from feature_builder import DATE_COLUMNS, TARGET_COLUMNS, _next_season, pair_periods
from feature_engineering import FEATURE_COLUMNS
from statistical_inference import _observations, predict_priors
from statistical_model import (
    MODEL_VERSION, build_lgbm_model, build_ridge_model, build_tree_model,
    construct_features, save_models, select_best_models, tune_model,
)
from train_statistical import SIDES, _period, _search_report
from utils import (build_metadata, load_cached_dataset, read_metadata, save_dataset,
                   sha256_file, validate_season, write_metadata)


DEFAULT_GRIDS = {
    "ridge": {"regressor__alpha": [0.1, 10, 100, 1000]},
    "tree": {"regressor__max_depth": [3, 6], "regressor__min_samples_leaf": [10, 30]},
    "lgbm": {"regressor__n_estimators": [50, 120], "regressor__num_leaves": [7, 15]},
}
BUILDERS = {"ridge": build_ridge_model, "tree": build_tree_model, "lgbm": build_lgbm_model}
ROLES = ("offensive", "defensive")
EXPOSURE = [f"{role}_possessions" for role in ROLES]
NOISE = [f"label_{role}_variance" for role in ROLES]


def _calendar(snapshots, dates, test, synthetic):
    origins = {}
    for season, frame in sorted(snapshots.items()):
        if validate_season(season) >= test:
            continue
        info = _observations(frame, synthetic)
        target = _next_season(season)
        if season not in dates or target not in dates:
            raise ValueError(f"Missing dates for {season} or {target}.")
        start, end = map(pd.Timestamp, dates[season])
        next_start, next_end = map(pd.Timestamp, dates[target])
        if (any(pd.isna(d) or d.tz is not None or d != d.normalize()
                for d in (start, end, next_start, next_end))
                or not int(season[:4]) <= start.year <= end.year <= int(season[:4]) + 1
                or not int(target[:4]) <= next_start.year <= next_end.year <= int(target[:4]) + 1
                or not info["season"].eq(season).all() or not info["observation_date"].eq(end).all()
                or not pd.to_datetime(frame["observation_start_date"]).eq(start).all()
                or not start <= end < next_start <= next_end):
            raise ValueError(f"Snapshot and target periods must match the calendar and be disjoint at {season}.")
        origins[target] = frame
    if test not in origins:
        raise ValueError(f"No prior-season snapshot available for {test}.")
    return origins


def _panel(snapshot, labels, season, dates, threshold):
    required = {"player_id", "offensive_rapm", "defensive_rapm", *EXPOSURE}
    if not labels.columns.is_unique or required - set(labels):
        raise ValueError(f"Invalid RAPM label schema for {season}. Missing {sorted(required - set(labels))}.")
    if "is_synthetic" in labels and (not pd.api.types.is_bool_dtype(labels["is_synthetic"])
            or not labels["is_synthetic"].eq(snapshot["is_synthetic"].iloc[0]).fillna(False).all()):
        raise ValueError(f"Mixed or inconsistent RAPM label provenance for {season}.")
    exposure = labels[EXPOSURE].to_numpy(dtype=float)
    if (not np.isfinite(exposure).all() or (exposure < 0).any()
            or labels["player_id"].duplicated().any()):
        raise ValueError(f"Expected nonnegative finite exposure and unique label IDs for {season}.")
    eligible = labels.loc[(exposure >= threshold).all(axis=1)]
    return pair_periods(snapshot, eligible, target_season=season,
                        target_start_date=dates[season][0], target_end_date=dates[season][1])


def _fit(train, validation, grids, seed):
    searches = {}
    with threadpool_limits(limits=1):
        for family, builder in BUILDERS.items():
            for side, target in SIDES.items():
                pipeline = builder()
                if family != "ridge":
                    pipeline.set_params(regressor__random_state=seed)
                searches[family, side] = tune_model(
                    pipeline, grids[family], train, validation, target, n_jobs=1
                )
    return searches, select_best_models(searches)


def _prior_scale(history, cutoff, synthetic):
    if not history:
        return None, {"method": "unavailable", "rows": 0, "target_seasons": []}
    past = pd.concat(history, ignore_index=True)
    if not past["target_end_date"].lt(cutoff).all():
        raise ValueError("Prior calibration includes outcomes unavailable before the forecast.")
    info = {"rows": len(past), "players": int(past["player_id"].nunique()),
            "target_seasons": sorted(past["target_season"].unique().tolist())}
    mse = np.array([np.mean((past[f"predicted_{role}_rapm"] - past[f"target_{role}_rapm"])**2)
                    for role in ROLES])
    if not np.isfinite(mse).all() or (mse <= 0).any():
        return None, {**info, "method": "unavailable", "reason": "degenerate forecast errors"}
    scales = {f"{role}_std": float(np.sqrt(value)) for role, value in zip(ROLES, mse, strict=True)}
    info["method"] = "historical OOS RMSE proxy including RAPM label noise"
    if not synthetic and len(info["target_seasons"]) >= 2 and info["players"] >= 100:
        if set(NOISE).issubset(past) and not past[NOISE].isna().any().any():
            noise = past[NOISE].to_numpy(dtype=float)
            if not np.isfinite(noise).all() or (noise <= 0).any():
                raise ValueError("RAPM label variances must be finite and positive.")
            if (mse > noise.mean(axis=0)).all():
                scales = estimate_prior_scales(past, as_of=cutoff)
                info["method"] = "historical OOS MSE minus estimated RAPM label variance, square rooted"
            else:
                info["reason"] = "nonpositive noise-adjusted estimate for at least one role"
        else:
            info["reason"] = "incomplete RAPM label variance estimates"
    else:
        info["reason"] = "noise correction requires two historical seasons and 100 distinct real players"
    scales["missing_std"] = max(4.0, 2 * max(scales.values()))
    # Pool sparse playing-time groups toward the historical role MSE.
    if not synthetic:
        by_minutes = []
        bands = np.searchsorted([500., 1500.], past.minutes.to_numpy(float), side="right")
        errors = np.column_stack([(past[f"predicted_{role}_rapm"] - past[f"target_{role}_rapm"])**2
                                  for role in ROLES])
        for i in range(3):
            mask = (bands == i) & past.minutes.notna().to_numpy()
            ratio = (errors[mask].sum(axis=0) + 50 * mse) / ((mask.sum() + 50) * mse)
            by_minutes.append({"rows": int(mask.sum()), "variance_ratio": ratio.tolist()})
        info["previous_minutes_bands"] = by_minutes
    info.update(scales=scales, missing_policy="max(4, twice the larger role scale), heuristic")
    return scales, info


def _save_frame(frame, path, dataset, synthetic):
    meta = build_metadata(dataset=dataset, source="CourtIndex expanding-season statistical models", frame=frame)
    meta.update(is_synthetic=synthetic, dataset_provenance="synthetic" if synthetic else "real")
    if dataset.startswith("phase3-"):
        meta.update(feature_columns=list(FEATURE_COLUMNS), target_columns=list(TARGET_COLUMNS),
                    date_columns=list(DATE_COLUMNS))
    return save_dataset(frame, path, metadata=meta)


def _fit_origin(folder, snapshot, history, season, scale_info, config):
    train = pd.concat(history[:-1], ignore_index=True)
    validation = history[-1]
    if validation["target_end_date"].max() > pd.Timestamp(snapshot["observation_date"].iloc[0]):
        raise ValueError("Training labels are unavailable at the prediction cutoff.")
    searches, winners = _fit(train, validation, config["grids"], config["seed"])
    development = pd.concat([train, validation], ignore_index=True)
    synthetic = config["is_synthetic"]
    dataset = "phase3-synthetic" if synthetic else "phase3-training"
    path = _save_frame(development, folder / "development.parquet", dataset, synthetic)
    save_models(winners, folder, verbose=False)
    search_report = _search_report(searches)
    for family in BUILDERS:
        candidates = {side: (family, searches[family, side]) for side in SIDES}
        save_models(candidates, folder / "candidates" / family, verbose=False)
        for side in SIDES:
            relative = Path("candidates") / family / f"{side}_model.joblib"
            search_report[f"{family}_{side}"].update(path=str(relative), sha256=sha256_file(folder / relative))
    meta = {
        **config, "dataset": dataset, "dataset_sha256": sha256_file(path),
        "periods": {"train": _period(train), "validation": _period(validation)},
        "training_target_seasons": sorted(train["target_season"].unique().tolist()),
        "validation_target_season": validation["target_season"].iloc[0],
        "forecast_target_season": season, "forecast_rows": len(snapshot),
        "trained_through": validation["target_end_date"].max().date().isoformat(),
        "searches": search_report, "prior_scale": scale_info,
        "models": {
            side: {"model_type": family, "hyperparameters": search.best_params_,
                   "regressor_parameters": search.best_estimator_.named_steps["regressor"].get_params(),
                   "sha256": sha256_file(folder / f"{side}_model.joblib")}
            for side, (family, search) in winners.items()
        },
    }
    write_metadata(folder / "metadata.json", meta)
    forecast = predict_priors(snapshot, folder, synthetic=synthetic)
    _save_frame(forecast, folder / "priors.parquet", "phase6-priors", synthetic)
    predictions = forecast.assign(trained_through=pd.Timestamp(meta["trained_through"]))
    features = construct_features(snapshot)
    for side, target in SIDES.items():
        predictions[f"mean_{side}"] = development[target].mean()
        for family in BUILDERS:
            predictions[f"{family}_{side}"] = searches[family, side].best_estimator_.predict(features)
        predictions[f"selected_{side}"] = predictions[f"{winners[side][0]}_{side}"]
        if not np.allclose(predictions[f"selected_{side}"], forecast[target.replace("target_", "predicted_")]):
            raise RuntimeError("Statistical predictions changed after reloading the saved pipelines.")
    return forecast, predictions, meta


def _metrics(scored):
    result = {}
    for model in ("mean", *BUILDERS, "selected"):
        result[model] = {}
        for side, target in {**SIDES, "combined": None}.items():
            actual = scored[target] if target else scored[list(TARGET_COLUMNS)].sum(axis=1)
            estimate = (scored[f"{model}_{side}"] if target
                        else scored[f"{model}_offense"] + scored[f"{model}_defense"])
            values = {key: value if np.isfinite(value) else None
                      for key, value in evaluate_predictions(actual, estimate).items()}
            values["rows"] = len(actual)
            result[model][side] = values
            for metric in ("mae", "rmse"):
                baseline = result["mean"][side][metric]
                values[f"{metric}_improvement_pct"] = (
                    100 * (baseline - values[metric]) / baseline if baseline > 0 else None
                )
    return result


def _strata(scored):
    result = {}
    for key, values, bounds in (
        ("observation_minutes", scored["minutes"], [0, 500, 1500, np.inf]),
        ("min_target_role_possessions", scored[EXPOSURE].min(axis=1), [0, 1000, 3000, np.inf]),
    ):
        bins = pd.cut(values, bounds, right=False)
        result[key] = {str(group): _metrics(part)
                       for group, part in scored.groupby(bins, observed=True)}
        if bins.isna().any():
            result[key]["missing"] = _metrics(scored.loc[bins.isna()])
    return result


def _score_origin(folder, predictions, eligible, labels, meta, period):
    cols = ["player_id", "minutes", "target_start_date", "target_end_date", *TARGET_COLUMNS]
    scored = predictions.merge(eligible[cols], on="player_id", validate="one_to_one")
    scored = scored.merge(labels[["player_id", *EXPOSURE, *[k for k in NOISE if k in labels]]],
                          on="player_id", validate="one_to_one")
    _save_frame(scored, folder / "player_errors.parquet", "phase6-player-errors", meta["is_synthetic"])
    meta.update(scored_rows=len(scored), metrics=_metrics(scored), strata=_strata(scored))
    meta["periods"][period] = _period(eligible)
    write_metadata(folder / "metadata.json", meta)
    return scored


def fit_historical_models(snapshots, targets, dates, *, test_season, output_dir,
                          synthetic=False, seed=42, grids=None, min_exposure=500):
    test_season = validate_season(test_season)
    grids = DEFAULT_GRIDS if grids is None else grids
    if (type(synthetic) is not bool or set(grids) != set(BUILDERS)
            or not np.isfinite(min_exposure) or min_exposure < 0):
        raise ValueError("Use explicit provenance, all three model grids and a nonnegative exposure floor.")
    origins = _calendar(snapshots, dates, test_season, synthetic)
    scope = "synthetic" if synthetic else "real"
    root = Path(output_dir) / scope
    config = {
        "dataset_provenance": scope, "is_synthetic": synthetic, "model_version": MODEL_VERSION,
        "seed": seed, "grids": grids, "min_role_possessions": min_exposure, "test_season": test_season,
        "feature_columns": list(FEATURE_COLUMNS), "target_columns": list(TARGET_COLUMNS),
        "target_definitions": dict(zip(TARGET_COLUMNS, ("points added", "points prevented"), strict=True)),
        "units": "next regular season RAPM per 100 possessions",
        "selection": "minimum prior-season validation MAE independently by role, then refit on development",
        "dependencies": {"python": platform.python_version(), **{
            key: version(key) for key in ("scikit-learn", "lightgbm", "joblib", "numpy", "pandas", "scipy", "pyarrow")
        }},
    }
    report = {**config, "origins": {}, "skipped": {}}
    forecasts, scales, panels, errors = {}, {}, [], []
    for season, snapshot in origins.items():
        folder = root / season
        if len(panels) >= 2:
            scales[season], scale_info = _prior_scale(errors, pd.Timestamp(dates[season][0]), synthetic)
            forecasts[season], predictions, meta = _fit_origin(
                folder, snapshot, panels, season, scale_info, config
            )
            report["origins"][season] = meta
            if season == test_season and season not in targets:
                _save_frame(predictions, folder / "pending.parquet", "phase6-pending", synthetic)
                meta["pending_sha256"] = sha256_file(folder / "pending.parquet")
                write_metadata(folder / "metadata.json", meta)
        else:
            report["skipped"][season] = "requires earlier labeled training and validation periods"
        if season not in targets:
            continue
        labels = targets[season]
        panel = _panel(snapshot, labels, season, dates, min_exposure)
        if season != test_season:
            panels.append(panel)
        if season not in forecasts:
            continue
        scored = _score_origin(folder, predictions, panel, labels, meta,
                               "test" if season == test_season else "forecast")
        if season != test_season:
            errors.append(scored)
    if test_season not in forecasts:
        raise ValueError(f"Insufficient labeled history to train and validate before {test_season}.")
    if errors:
        pooled = pd.concat(errors, ignore_index=True)
        report.update(pooled_development=_metrics(pooled), pooled_development_strata=_strata(pooled))
    write_metadata(root / "statistical_report.json", report)
    return forecasts, scales, report


def score_player_test(panel, directory):
    folder = directory / panel.test
    meta = read_metadata(folder / "metadata.json")
    path = folder / "pending.parquet"
    locked = read_metadata(directory / "statistical_report.json")["origins"][panel.test]
    if (meta["dataset_provenance"] != panel.scope or meta["forecast_target_season"] != panel.test
            or sha256_file(path) != locked["pending_sha256"]
            or meta["min_role_possessions"] != locked["min_role_possessions"]):
        raise ValueError("Pending player forecasts disagree with the locked test period.")
    pending = load_cached_dataset(path)
    if pending is None:
        raise ValueError("Invalid pending forecast cache")
    labels = panel.read(panel.test, "labels")
    eligible = _panel(panel.read(panel.validation, "features"), labels, panel.test,
                      panel.dates, meta["min_role_possessions"])
    _score_origin(folder, pending, eligible, labels, meta, "test")
    return {k: meta[k] for k in ("scored_rows", "metrics", "strata", "periods")}
