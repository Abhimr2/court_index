from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.linalg import cholesky

from bayesian_ratings import center_posterior
from feature_sources import SEASON_TYPE
from rapm import MIN_SIDE_POSSESSIONS, _check_index
from rating_engine import RATING_SCALE_VERSION, generate_player_ratings, rank_players
from utils import (
    build_metadata, load_cached_dataset, metadata_path, read_metadata, save_dataset,
    sha256_file, validate_season, write_metadata,
)

MODEL_VERSION = "courtindex-dynamic-v1"
ORDER = ["offense", "defense"]
FILES = ("state.npz", "history.parquet", "history.metadata.json")
CONTEXT = ("is_synthetic", "dataset_provenance", "model_version", "season", "phase4_cutoff")


def _day(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError("Expected a timezone-free checkpoint day.")
    return result


def _context(state):
    synthetic = state["is_synthetic"]
    scope = "synthetic" if synthetic else "real"
    if (type(synthetic) is not bool or state["dataset_provenance"] != scope
            or state["model_version"] != MODEL_VERSION):
        raise ValueError("Dynamic state provenance or model version mismatch.")
    validate_season(state["season"])
    date = _day(state["date"])
    if _day(state["phase4_cutoff"]) > date:
        raise ValueError("Checkpoint predates its Phase 4 cutoff.")
    return {
        **{key: state[key] for key in CONTEXT}, "season_type": SEASON_TYPE,
        "observation_date": date.date().isoformat(), "rating_scale_version": RATING_SCALE_VERSION,
    }


def report_state(state, summary_fn):
    context = _context(state)
    if "observed_through" in state:
        context["observation_date"] = _day(state["observed_through"]).date().isoformat()
    index = state["player_index"]
    n = len(index)
    _check_index(index, len(state["mean"]))
    exposure = np.asarray(state["exposure"])
    mean, covariance, intercept = center_posterior(
        state["mean"], state["covariance"], state["intercept"], exposure,
    )
    snapshot = summary_fn({**state, "mean": mean, "covariance": covariance, "intercept": intercept})
    slots = snapshot["player_id"].map(index).to_numpy(dtype=int)
    off, defense = exposure[slots], exposure[n + slots]
    history = snapshot.assign(
        **context, player_index=slots, scoring_intercept=intercept,
        offensive_defensive_covariance=covariance[slots, n + slots],
        offensive_possessions=off, defensive_possessions=defense, total_possessions=off + defense,
        sample_quality=np.where(np.minimum(off, defense) < MIN_SIDE_POSSESSIONS,
                                "insufficient_data", "standard"),
    )
    return rank_players(generate_player_ratings(history))


def _validate_history(state, history):
    context = _context(state)
    for name, expected in context.items():
        if name != "observation_date" and not history[name].eq(expected).fillna(False).all():
            raise ValueError(f"History disagrees with checkpoint {name}.")
    dates = pd.to_datetime(history["date"], errors="coerce")
    index = state["player_index"]
    if (history.empty or history["is_synthetic"].dtype.kind != "b" or dates.isna().any()
            or not dates.is_monotonic_increasing or not dates.eq(dates.dt.normalize()).all()
            or dates.min() != _day(state["phase4_cutoff"]) or dates.max() != state["date"]
            or not history["observation_date"].eq(dates.dt.strftime("%Y-%m-%d")).fillna(False).all()
            or history.duplicated(["date", "player_id"]).any()
            or not history["player_id"].map(index).eq(history["player_index"]).fillna(False).all()):
        raise ValueError("Invalid checkpoint history dates, player indices or duplicate rows.")
    last = history.loc[dates == state["date"]].sort_values("player_index")
    if len(last) != len(index):
        raise ValueError("Incomplete final rating roster.")
    mean, cov, intercept = center_posterior(
        state["mean"], state["covariance"], state["intercept"], state["exposure"],
    )
    n = len(index)
    for i, role in enumerate(("offensive", "defensive")):
        block = slice(i * n, (i + 1) * n)
        if (not np.allclose(last[f"{role}_rapm"], mean[block])
                or not np.allclose(last[f"{role}_std"] ** 2, np.diag(cov)[block])
                or not np.array_equal(last[f"{role}_possessions"], state["exposure"][block])):
            raise ValueError("History disagrees with the final player state.")
    if not np.allclose(last["scoring_intercept"], intercept):
        raise ValueError("History disagrees with the centered intercept.")


def _restore(path, meta):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    ids = arrays["player_ids"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(set(ids)) != len(ids)
            or ids.tolist() != meta["player_ids"]):
        raise ValueError("Invalid checkpoint player order.")
    index = {int(pid): i for i, pid in enumerate(ids)}
    _check_index(index, len(arrays["mean"]))
    processed = arrays["processed_ids"]
    if (processed.ndim != 1 or processed.dtype.kind != "U" or len(set(processed)) != len(processed)
            or len(processed) != meta["processed_count"] or np.any(processed == "")):
        raise ValueError("Invalid processed observation identifiers.")
    appearances = arrays["last_played_dates"]
    date = _day(meta["observation_date"])
    if (appearances.shape != ids.shape or appearances.dtype.kind != "M"
            or (appearances > date.to_datetime64()).any()):
        raise ValueError("Invalid checkpoint last appearance dates.")
    last = {int(p): _day(d) for p, d in zip(ids, appearances, strict=True) if not np.isnat(d)}
    state = {
        **{key: meta[key] for key in CONTEXT}, "date": date, "player_index": index,
        "processed_ids": frozenset(processed.tolist()), "last_played_dates": last,
        "intercept": arrays["intercept"].item(), "exposure": arrays["exposure"],
        "mean": arrays["mean"], "covariance": arrays["covariance"],
    }
    return state


def _experiment_hash(metadata):
    encoded = json.dumps(metadata.get("experiment"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_checkpoint(directory, *, synthetic=False):
    root = Path(directory)
    meta = read_metadata(root / "metadata.json")
    if (type(synthetic) is not bool or meta.get("is_synthetic") is not synthetic
            or meta.get("model_version") != MODEL_VERSION or meta.get("coefficient_order") != ORDER
            or meta.get("dataset_provenance") != ("synthetic" if synthetic else "real")
            or meta.get("rating_scale_version") != RATING_SCALE_VERSION or meta.get("season_type") != SEASON_TYPE):
        raise ValueError("Checkpoint provenance, version or coefficient order mismatch.")
    for name in FILES:
        path = root / name
        if (path.is_symlink() or not path.is_file()
                or sha256_file(path) != meta.get("sha256", {}).get(name)):
            raise ValueError(f"Missing or invalid {name} checksum.")
    sidecar = read_metadata(root / "history.metadata.json")
    history = load_cached_dataset(root / "history.parquet")
    dataset = "dynamic-history-synthetic" if synthetic else "dynamic-history"
    if (history is None or sidecar.get("is_synthetic") is not synthetic or sidecar["dataset"] != dataset
            or sidecar.get("experiment_sha256") != _experiment_hash(meta)
            or sidecar["request"].get("run_id") != meta["run_id"] or sidecar["source"] != MODEL_VERSION
            or sidecar["season"] != meta["season"] or sidecar["season_type"] != SEASON_TYPE
            or sidecar["observation_date"] != meta["observation_date"]):
        raise ValueError("Checkpoint history provenance or metadata mismatch.")
    state = _restore(root / "state.npz", meta)
    _validate_history(state, history)
    # Singular Gaussian states are valid. Tolerate floating-point roundoff near zero.
    check = state["covariance"].astype(float, copy=True)
    check[np.diag_indices(len(check))] += 1e-12 * max(1.0, np.max(np.abs(check)))
    try:
        cholesky(check, overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError as error:
        raise ValueError("Checkpoint covariance must be positive semidefinite.") from error
    return state, history, meta


def save_checkpoint(output_dir, state, history, metadata):
    if "observed_through" in state:
        raise ValueError("Only filtered states may be checkpointed. This is a forecast.")
    context = _context(state)
    if any(key in metadata and metadata[key] != value for key, value in context.items()):
        raise ValueError("Conflicting checkpoint metadata and state.")
    now = datetime.now(timezone.utc)
    run_id = metadata.get("run_id", now.strftime("%Y%m%dT%H%M%S%fZ"))
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Invalid checkpoint run ID.")
    parent = Path(output_dir) / context["dataset_provenance"]
    destination = parent / run_id
    if destination.exists():
        raise ValueError("Checkpoint already exists. Use a new run ID.")
    synthetic = context["is_synthetic"]
    index = state["player_index"]
    _check_index(index, len(state["mean"]))
    ids = sorted(index, key=index.get)
    processed = state["processed_ids"]
    if (any(not isinstance(key, str) or not key.strip() for key in processed)
            or not set(state["last_played_dates"]).issubset(index)):
        raise ValueError("Invalid observation IDs or last appearance roster.")
    last = [_day(state["last_played_dates"][pid]) if pid in state["last_played_dates"] else None for pid in ids]
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as staging:
        stage = Path(staging)
        path = stage / "history.parquet"
        if metadata_path(path).parent != stage:
            raise ValueError("Store checkpoints outside the raw and processed dataset trees.")
        sidecar = build_metadata(
            dataset="dynamic-history-synthetic" if synthetic else "dynamic-history", source=MODEL_VERSION,
            season=state["season"], season_type=SEASON_TYPE, frame=history, request={"run_id": run_id},
            notes="Fictional development data only." if synthetic else "Provisional dynamic estimates.",
        )
        save_dataset(history, path, metadata={
            **sidecar, **context, "experiment_sha256": _experiment_hash(metadata),
        })
        np.savez_compressed(
            stage / "state.npz", player_ids=np.asarray(ids, dtype=np.int64),
            processed_ids=np.asarray(sorted(processed), dtype=str),
            last_played_dates=np.asarray(last, dtype="datetime64[D]"),
            **{key: state[key] for key in ("mean", "covariance", "intercept", "exposure")},
        )
        manifest = {
            **metadata, **context, "run_id": run_id, "created_at": now.isoformat(),
            "player_ids": ids, "coefficient_order": ORDER, "processed_count": len(processed),
            "sha256": {name: sha256_file(stage / name) for name in FILES},
        }
        write_metadata(stage / "metadata.json", manifest)
        restored, table, _ = load_checkpoint(stage, synthetic=synthetic)
        if (not table.equals(history) or any(not np.array_equal(restored[key], state[key])
                for key in ("mean", "covariance", "exposure", "intercept"))
                or restored["processed_ids"] != frozenset(processed)):
            raise RuntimeError("Checkpoint changed during serialization.")
        stage.rename(destination)
    return destination
