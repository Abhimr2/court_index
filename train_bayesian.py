from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Sequence

from bayesian_artifacts import save_artifacts
from bayesian_calibration import estimate_prior_scales
from bayesian_evaluation import MODEL_VERSION, fit_and_evaluate
from bayesian_inputs import load_inputs
from bayesian_rapm import ALPHA_GRID
from feature_sources import SEASON_TYPE
from rating_engine import RATING_SCALE_VERSION
from utils import DEFAULT_DATA_DIR, load_cached_dataset, metadata_path, read_metadata, validate_season

DEFAULT_OUTPUT_DIR = Path("models/phase4")


def _prior_scales(path, *, synthetic, as_of):
    if synthetic:
        if path is not None:
            raise ValueError("Historical calibration data cannot be mixed into a synthetic run.")
        return ({"offensive_std": 1.5, "defensive_std": 2.0, "missing_std": 4.0},
                {"method": "provisional fictional development scales"})
    if path is None:
        raise ValueError("Real runs require --prior-history with earlier out-of-sample errors and label variances.")
    history = load_cached_dataset(path)
    if history is None:
        raise ValueError(f"Missing or invalid historical forecast cache at {path}.")
    meta = read_metadata(metadata_path(path))
    if meta["dataset"] != "prior-errors" or meta.get("is_synthetic") is not False:
        raise ValueError("Expected verified real prior-errors history.")
    scales = estimate_prior_scales(history, as_of=as_of)
    scales["missing_std"] = max(4.0, 2 * max(scales.values()))
    return scales, {
        "method": "historical forecast MSE minus independent label variance, provisional missing scale",
        "source": meta["source"], "sha256": meta["sha256"], "rows": len(history),
        "players": history["player_id"].nunique(), "seasons": sorted(history["target_season"].unique()),
        "available_before": as_of.date().isoformat(),
    }


def train_bayesian(*, model_dir, synthetic, season=None, data_dir=DEFAULT_DATA_DIR,
                   output_dir=DEFAULT_OUTPUT_DIR, seed=42, alpha_grid=ALPHA_GRID, prior_history=None):
    if type(synthetic) is not bool or (not synthetic and season is None):
        raise ValueError("Specify a mode and an explicit --season for real runs.")
    season = validate_season(season or "2024-25")
    grid = tuple(alpha_grid)
    frame, predictions, truth, coverage, provenance = load_inputs(
        Path(model_dir), Path(data_dir), season, synthetic=synthetic, seed=seed,
    )
    scales, calibration = _prior_scales(
        prior_history, synthetic=synthetic, as_of=frame["game_date"].min(),
    )
    ratings, arrays, report = fit_and_evaluate(
        frame, predictions, scales, synthetic=synthetic, truth=truth, alpha_grid=grid,
        season=season, trained_through=provenance["trained_through"],
    )
    now = datetime.now(timezone.utc)
    note = ("SYNTHETIC development only. Fictional players and possessions. No evidence of NBA accuracy."
            if synthetic else "Provisional NBA estimates. Interval coverage and rating scale require validation.")
    packages = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "joblib", "lightgbm", "nba_api")
    meta = {
        "run_id": now.strftime("%Y%m%dT%H%M%S%fZ"), "created_at": now.isoformat(),
        "model_version": MODEL_VERSION, "rating_scale_version": RATING_SCALE_VERSION,
        "season": season, "season_type": SEASON_TYPE,
        "dataset_provenance": "synthetic" if synthetic else "real", "is_synthetic": synthetic,
        "note": note, "prior": provenance, "possession_coverage": coverage,
        "prior_scales": scales, "calibration": calibration, "alpha_grid": list(grid),
        "configuration": {
            "solver": "lsqr", "tol": 1e-10, "max_iter": 10000, "fit_intercept": True,
            "target": "points scored per 100 possessions", "weights": "possession counts",
            "design": "five +1 offense, five -1 defense", "centering": "role exposure",
            "interval_level": 0.95, "split": "whole game dates near 60/20/20 by games",
            "fit_period": "development", "prior_covariance": "noise_variance / alpha * diag(prior_variance)",
        },
        "dependencies": {"python": platform.python_version(), **{p: version(p) for p in packages}},
        **report,
    }
    folder = save_artifacts(output_dir, ratings, arrays, meta)
    return {
        "model_dir": str(folder.resolve()), "model_version": MODEL_VERSION, "is_synthetic": synthetic,
        "players": len(ratings), "observation_date": report["observation_date"],
        "selected_alphas": {k: v["alpha"] for k, v in report["searches"].items()},
        "test_metrics": report["test_metrics"], "intervals": report["intervals"], "note": note,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit and evaluate CourtIndex Bayesian RAPM offline.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Simulate fictional development possessions")
    mode.add_argument("--real", action="store_true", help="Require real historical inputs and prior errors")
    parser.add_argument("--model-dir", required=True, type=Path, help="Trusted matching Phase 3 bundle")
    parser.add_argument("--season", help="Possession season, e.g. 2024-25 (synthetic default)")
    parser.add_argument("--prior-history", type=Path, help="Real prior-errors dataset with cache sidecar")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alpha-grid", nargs="+", type=float, default=ALPHA_GRID)
    parser.add_argument("--seed", type=int, help="Fictional possession seed (default 42)")
    args = parser.parse_args(argv)
    if args.real and args.seed is not None:
        parser.error("--seed is only available with --synthetic.")
    try:
        result = train_bayesian(
            model_dir=args.model_dir, synthetic=args.synthetic, season=args.season,
            data_dir=args.data_dir, output_dir=args.output_dir, prior_history=args.prior_history,
            seed=42 if args.seed is None else args.seed, alpha_grid=args.alpha_grid,
        )
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, ArithmeticError) as error:
        parser.exit(1, f"Bayesian RAPM failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
