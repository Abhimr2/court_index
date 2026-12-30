from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from feature_builder import TARGET_COLUMNS, _next_season
from feature_engineering import FEATURE_COLUMNS
from feature_sources import SEASON_TYPE
from statistical_model import MODEL_VERSION, construct_features, load_models
from utils import (
    build_metadata,
    load_cached_dataset,
    metadata_path,
    read_metadata,
    save_dataset,
    sha256_file,
)

IDENTITY = ("player_id", "season", "season_type", "observation_date")
MODEL_TYPES = {"ridge": "Ridge", "tree": "DecisionTreeRegressor", "lgbm": "LGBMRegressor"}


def load_bundle(
    model_dir: str | Path, *, synthetic: bool = False
) -> tuple[Pipeline, Pipeline, dict[str, Any]]:
    folder = Path(model_dir).resolve()
    manifest = folder / "metadata.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Missing local model metadata at {manifest}. Use train_statistical.py.")
    meta = read_metadata(manifest)
    scope = "synthetic" if synthetic else "real"
    dataset = "phase3-synthetic" if synthetic else "phase3-training"
    if (type(synthetic) is not bool or meta.get("is_synthetic") is not synthetic
            or meta.get("dataset_provenance") != scope or meta.get("dataset") != dataset):
        raise ValueError(f"Model provenance mismatch. Expected {scope} models.")
    if (meta.get("model_version") != MODEL_VERSION
            or meta.get("feature_columns") != list(FEATURE_COLUMNS)
            or meta.get("target_columns") != list(TARGET_COLUMNS)):
        raise ValueError("Model version or feature/target order does not match this installation.")
    if not re.fullmatch("[0-9a-f]{64}", str(meta.get("dataset_sha256", ""))):
        raise ValueError("Missing or malformed training dataset checksum.")
    cutoff = pd.to_datetime(meta.get("trained_through"), format="%Y-%m-%d", errors="coerce")
    validation_end = meta.get("periods", {}).get("validation", {}).get("target_end")
    if (not isinstance(cutoff, pd.Timestamp) or pd.isna(cutoff)
            or meta.get("trained_through") != validation_end):
        raise ValueError("Invalid training label cutoff in model metadata.")

    # Check both files before deserializing either. Only use trusted local joblib bundles.
    sides = ("offense", "defense")
    entries = meta.get("models")
    if not isinstance(entries, dict) or set(entries) != set(sides):
        raise ValueError("Expected one offense and one defense pipeline.")
    for side in sides:
        entry = entries[side]
        path = folder / f"{side}_model.joblib"
        if (not isinstance(entry, dict) or entry.get("model_type") not in MODEL_TYPES
                or path.is_symlink() or not path.is_file() or sha256_file(path) != entry.get("sha256")):
            raise ValueError(f"Invalid {side} model file, type or checksum at {path}.")
    offense, defense = load_models(folder)
    for side, model in zip(sides, (offense, defense), strict=True):
        expected = MODEL_TYPES[entries[side]["model_type"]]
        if (not isinstance(model, Pipeline) or list(getattr(model, "feature_names_in_", [])) != list(FEATURE_COLUMNS)
                or type(model.named_steps.get("regressor")).__name__ != expected):
            raise ValueError(f"The {side} pipeline does not match its saved type or feature order.")
    return offense, defense, meta


def _observations(frame: pd.DataFrame, synthetic: bool) -> pd.DataFrame:
    required = [*IDENTITY, "is_synthetic", *FEATURE_COLUMNS]
    missing = sorted(set(required) - set(frame.columns))
    if missing or frame.empty or not frame.columns.is_unique:
        raise ValueError(f"Expected nonempty observations with unique columns. Missing columns: {missing}")
    flags = frame["is_synthetic"]
    if (not pd.api.types.is_bool_dtype(flags) or flags.isna().any() or not flags.eq(synthetic).all()):
        raise ValueError("Observation provenance is mixed or disagrees with the requested synthetic flag.")
    info = frame[list(IDENTITY)].copy()
    if info.isna().any().any():
        raise ValueError("Player IDs, seasons and observation dates must be complete.")
    ids = info["player_id"]
    if (not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or (ids <= 0).any()
            or info.duplicated(["player_id", "season"]).any()):
        raise ValueError("Expected one positive integer player ID per player-season.")
    if not info["season_type"].eq(SEASON_TYPE).fillna(False).all():
        raise ValueError("Statistical priors require Regular Season observations.")
    info["target_season"] = info["season"].map(_next_season)
    dates = pd.to_datetime(info["observation_date"], errors="coerce")
    years = info["season"].str[:4].astype(int)
    if (dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all()
            or not (dates.dt.year - years).isin([0, 1]).all()
            or dates.groupby(info["season"]).nunique().gt(1).any()):
        raise ValueError("Expected a single valid observation cutoff date in each season.")
    info["observation_date"] = dates
    return info


def _predict(
    frame: pd.DataFrame, model_dir: str | Path, synthetic: bool, *, skip_early: bool,
    allow_missing: bool = False,
) -> pd.DataFrame:
    result = _observations(frame, synthetic)
    offense, defense, meta = load_bundle(model_dir, synthetic=synthetic)
    available = result["observation_date"] >= pd.Timestamp(meta["trained_through"])
    if not available.any() or (not skip_early and not available.all()):
        raise ValueError(f"Observation cutoff precedes training label availability on {meta['trained_through']}.")
    result = result.loc[available].copy()
    features = construct_features(frame.loc[available])
    result["predicted_offensive_rapm"] = offense.predict(features)
    result["predicted_defensive_rapm"] = defense.predict(features)
    result["predicted_total_rapm"] = result["predicted_offensive_rapm"] + result["predicted_defensive_rapm"]
    if allow_missing:
        columns = result.filter(like="predicted_").columns
        result[columns] = result[columns].where(np.isfinite(result[columns]))
    elif not np.isfinite(result.filter(like="predicted_").to_numpy()).all():
        raise ValueError("Model produced nonfinite RAPM predictions.")
    return result.assign(
        model_version=meta["model_version"],
        dataset_provenance=meta["dataset_provenance"],
        is_synthetic=synthetic,
        training_dataset_sha256=meta["dataset_sha256"],
    )


def predict_priors(
    frame: pd.DataFrame, model_dir: str | Path, *, synthetic: bool = False, allow_missing: bool = False,
) -> pd.DataFrame:
    return _predict(frame, model_dir, synthetic, skip_early=False, allow_missing=allow_missing)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict next-season RAPM using trusted local Phase 3 pipelines.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory containing metadata.json and both pipelines")
    parser.add_argument("--input", type=Path, required=True, help="Phase 3 observations or labeled panel with a sidecar")
    parser.add_argument("--output", type=Path, required=True, help="Output Parquet or CSV path")
    parser.add_argument("--synthetic", action="store_true", help="Explicitly allow only synthetic models and observations")
    args = parser.parse_args(argv)
    try:
        protected = {args.input.resolve(), metadata_path(args.input).resolve()}
        for path in (args.output, metadata_path(args.output)):
            if path.resolve() in protected or path.resolve().is_relative_to(args.model_dir.resolve()):
                raise ValueError("Use a separate output path outside the model bundle and input cache.")
        frame = load_cached_dataset(args.input)
        if frame is None:
            raise ValueError(f"Missing or invalid Phase 3 input cache at {args.input}.")
        source = read_metadata(metadata_path(args.input))
        allowed = {"phase3-synthetic"} if args.synthetic else {"player-features", "phase3-training"}
        if (source["dataset"] not in allowed or source.get("is_synthetic") is not args.synthetic
                or source.get("feature_columns") != list(FEATURE_COLUMNS)):
            raise ValueError("Input cache provenance or feature order does not match the requested mode.")
        predictions = _predict(frame, args.model_dir, args.synthetic, skip_early=True)
        excluded = len(frame) - len(predictions)
        dataset = "statistical-priors-synthetic" if args.synthetic else "statistical-priors"
        note = "Synthetic development predictions only. No NBA ratings." if args.synthetic else "Next-season RAPM estimates."
        meta = build_metadata(dataset=dataset, source=MODEL_VERSION, frame=predictions, notes=[note])
        meta.update(
            is_synthetic=args.synthetic, input_sha256=source["sha256"],
            training_dataset_sha256=predictions["training_dataset_sha256"].iloc[0],
            model_metadata_sha256=sha256_file(args.model_dir / "metadata.json"),
            excluded_early_rows=excluded,
        )
        save_dataset(predictions, args.output, metadata=meta)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Inference failed: {error}\n")
    print(json.dumps({
        "output": str(args.output.resolve()), "rows": len(predictions), "excluded_early_rows": excluded,
        "is_synthetic": args.synthetic, "note": note,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
