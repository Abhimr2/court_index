from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from typing import Sequence

from joblib import parallel_config
import numpy as np
import pandas as pd
from sklearn.base import clone

from feature_builder import DATE_COLUMNS, TARGET_COLUMNS, TRAINING_COLUMNS
from feature_engineering import FEATURE_COLUMNS
from statistical_explanations import explain_model, permutation_importance_table, shap_summary
from statistical_inference import load_bundle
from statistical_model import (
    MODEL_VERSION, construct_features, evaluate_baseline, evaluate_best_models,
    evaluate_model, save_models, select_best_models, split_dataset, tune_all_models,
)
from utils import (
    DEFAULT_DATA_DIR, dataset_path, load_cached_dataset, metadata_path,
    read_metadata, sha256_file, write_metadata,
)

SIDES = dict(zip(("offense", "defense"), TARGET_COLUMNS, strict=True))
DEFAULT_OUTPUT_DIR = Path("models/phase3")


def load_training_data(data_dir: Path, *, synthetic: bool):
    name = "phase3-synthetic" if synthetic else "phase3-training"
    path = dataset_path(data_dir, "processed", name)
    frame = load_cached_dataset(path, required_columns=TRAINING_COLUMNS)
    if frame is None:
        raise ValueError(
            f"Missing or invalid labeled cache at {path}. Build it with feature_builder.py. "
            "An unlabeled player snapshot cannot be used for training."
        )
    meta = read_metadata(metadata_path(path))
    if (meta["dataset"] != name or meta.get("is_synthetic") is not synthetic
            or not pd.api.types.is_bool_dtype(frame["is_synthetic"])
            or not frame["is_synthetic"].eq(synthetic).fillna(False).all()):
        raise ValueError("Dataset provenance does not match the requested training mode.")
    if (meta.get("feature_columns") != list(FEATURE_COLUMNS)
            or meta.get("target_columns") != list(TARGET_COLUMNS)
            or meta.get("date_columns") != list(DATE_COLUMNS)):
        raise ValueError("Labeled dataset schema does not match the Phase 3 column lists.")
    return frame, meta


def _period(frame):
    return {
        "seasons": sorted(frame["season"].unique().tolist()),
        "rows": len(frame),
        "observation_start": frame["observation_start_date"].min().date().isoformat(),
        "first_cutoff": frame["observation_date"].min().date().isoformat(),
        "last_cutoff": frame["observation_date"].max().date().isoformat(),
        "target_start": frame["target_start_date"].min().date().isoformat(),
        "target_end": frame["target_end_date"].max().date().isoformat(),
    }


def _baselines(history, future):
    return {
        side: evaluate_baseline(history, future, target)
        for side, target in {**SIDES, "combined": "combined"}.items()
    }


def _validation_report(winners, train, validation, repeats, include_shap):
    X_train = construct_features(train)
    X_val = construct_features(validation)
    metrics, explanations, predictions = {}, {}, {}
    for side, target in SIDES.items():
        _, search = winners[side]
        # GridSearchCV has already refitted best_estimator_ on development data.
        fitted = clone(search.best_estimator_).fit(X_train, train[target])
        predictions[side] = fitted.predict(X_val)
        metrics[side] = evaluate_model(validation[target], predictions[side])
        if not np.isclose(metrics[side]["mae"], -search.best_score_, atol=1e-10, rtol=1e-8):
            raise RuntimeError(f"Could not reproduce the validation MAE for {side}.")
        explanations[side] = {
            "permutation": permutation_importance_table(
                fitted, X_val, validation[target], repeats=repeats
            ).to_dict("records")
        }
        if include_shap:
            explanations[side]["shap"] = shap_summary(fitted, X_val).to_dict("records")
    metrics["combined"] = evaluate_model(
        validation[list(TARGET_COLUMNS)].sum(axis=1), predictions["offense"] + predictions["defense"]
    )
    return metrics, explanations


def _search_report(searches):
    return {
        f"{family}_{side}": {
            "validation_mae": -float(search.best_score_),
            "best_params": search.best_params_,
            "candidates": len(search.cv_results_["params"]),
            "grid": search.param_grid,
        }
        for (family, side), search in searches.items()
    }


def _publish(winners, metadata, explanations, root, verification_frame):
    scope = metadata["dataset_provenance"]
    folder = root / scope
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / metadata["run_id"]
    with TemporaryDirectory(dir=folder) as temporary:
        stage = Path(temporary)
        save_models(winners, stage, verbose=False)
        for side, (family, search) in winners.items():
            metadata["models"][side] = {
                "model_type": family,
                "hyperparameters": search.best_params_,
                "regressor_parameters": search.best_estimator_.named_steps["regressor"].get_params(),
                "sha256": sha256_file(stage / f"{side}_model.joblib"),
            }
        json.dumps(explanations, allow_nan=False)
        write_metadata(stage / "explanations.json", explanations)
        metadata["explanations_sha256"] = sha256_file(stage / "explanations.json")
        json.dumps(metadata, allow_nan=False)
        write_metadata(stage / "metadata.json", metadata)
        offense, defense, _ = load_bundle(stage, synthetic=metadata["is_synthetic"])
        X = construct_features(verification_frame)
        for side, restored in (("offense", offense), ("defense", defense)):
            original = winners[side][1].best_estimator_
            if not np.allclose(original.predict(X), restored.predict(X), rtol=1e-12, atol=1e-12):
                raise RuntimeError(f"Reloaded {side} predictions differ from the fitted pipeline.")
        stage.rename(destination)
    return destination


def train_statistical(
    *, synthetic: bool, data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR, validation_seasons: int = 1,
    test_seasons: int = 2, n_jobs: int = 1, permutation_repeats: int = 5, shap: bool = False,
) -> dict:
    if permutation_repeats < 1 or n_jobs < 1:
        raise ValueError("Use positive worker and permutation repeat counts.")
    if shap and find_spec("shap") is None:
        raise ImportError("Optional SHAP requires python -m pip install shap. Omit --shap to skip it.")
    frame, source = load_training_data(Path(data_dir), synthetic=synthetic)
    train, validation, test = split_dataset(
        frame, validation_seasons=validation_seasons, test_seasons=test_seasons
    )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        searches = tune_all_models(train, validation, n_jobs=n_jobs)
    winners = select_best_models(searches)
    validation_metrics, validation_explanations = _validation_report(
        winners, train, validation, permutation_repeats, shap
    )
    explanations = {
        "development_refits": {
            f"{family}_{side}": explain_model(search.best_estimator_).to_dict("records")
            for (family, side), search in searches.items()
        },
        "training_only_on_validation": validation_explanations,
        "permutation_repeats": permutation_repeats,
        "permutation_units": "increase in validation MAE",
        "shap_enabled": shap,
    }

    development = pd.concat([train, validation], ignore_index=True)
    metrics = {
        "validation": {"selected": validation_metrics, "baseline": _baselines(train, validation)},
        "test": {
            "selected": evaluate_best_models(winners, test),
            "baseline": _baselines(development, test),
        },
    }
    now = datetime.now(timezone.utc)
    scope = "synthetic" if synthetic else "real"
    periods = {"train": _period(train), "validation": _period(validation), "test": _period(test)}
    packages = ["scikit-learn", "lightgbm", "joblib", "numpy", "pandas", "scipy", "pyarrow"]
    if shap:
        packages.append("shap")
    metadata = {
        "run_id": now.strftime("%Y%m%dT%H%M%S%fZ"),
        "created_at": now.isoformat(), "model_version": MODEL_VERSION,
        "dataset_provenance": scope, "is_synthetic": synthetic,
        "dataset": source["dataset"], "dataset_sha256": source["sha256"],
        "source_provenance": source.get("provenance", {}),
        "feature_columns": list(FEATURE_COLUMNS), "target_columns": list(TARGET_COLUMNS),
        "target_definitions": {
            TARGET_COLUMNS[0]: "next regular season points added per 100 eligible possessions",
            TARGET_COLUMNS[1]: "next regular season points prevented per 100 eligible possessions",
        },
        "periods": periods, "trained_through": periods["validation"]["target_end"],
        "selection": "minimum validation MAE independently for each target",
        "searches": _search_report(searches), "metrics": metrics,
        "dependencies": {"python": platform.python_version(), **{pkg: version(pkg) for pkg in packages}},
        "note": "Synthetic development only. No evidence of NBA accuracy." if synthetic
                else "Statistical estimates only. No prior uncertainty has been calibrated.",
        "models": {},
    }
    directory = _publish(winners, metadata, explanations, Path(output_dir), validation)
    return {
        "model_dir": str(directory.resolve()), "is_synthetic": synthetic, "note": metadata["note"],
        "selected": {side: family for side, (family, _) in winners.items()},
        "periods": periods, "metrics": metrics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train two next-season impact pipelines from a labeled cache.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Use fictional Phase 3 development data")
    mode.add_argument("--real", action="store_true", help="Require real, labeled Phase 3 data")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Root for separate versioned runs")
    parser.add_argument("--validation-seasons", type=int, default=1)
    parser.add_argument("--test-seasons", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel grid workers, one LightGBM thread each")
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--shap", action="store_true", help="Add optional sampled SHAP explanations")
    args = vars(parser.parse_args(argv))
    args.pop("real")
    try:
        result = train_statistical(**args)
    except (ValueError, RuntimeError, OSError, ImportError, TypeError) as error:
        parser.exit(1, f"Statistical training failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
