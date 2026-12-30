from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bayesian_evaluation import MODEL_VERSION
from bayesian_ratings import center_posterior
from feature_engineering import FEATURE_COLUMNS
from feature_sources import SEASON_TYPE
from utils import (
    build_metadata, load_cached_dataset, metadata_path, read_metadata, save_dataset,
    sha256_file, write_metadata,
)

ORDER = ["offense", "defense"]
FILES = ("posterior.npz", "ratings.parquet", "ratings.metadata.json")


def _validate_state(ratings, arrays, meta):
    ordered = ratings.sort_values("player_index")
    ids = arrays["player_ids"]
    n = len(ids)
    if (not n or ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids <= 0)
            or len(np.unique(ids)) != n or meta["player_ids"] != ids.tolist()
            or not np.array_equal(ordered["player_index"], np.arange(n))
            or not np.array_equal(ordered["player_id"], ids)):
        raise ValueError("Saved player order disagrees with the ratings or manifest.")
    shapes = {
        "player_ids": (n,), "posterior": (2*n,), "covariance": (2*n, 2*n), "intercept": (),
        "raw_posterior": (2*n,), "raw_covariance": (2*n, 2*n), "raw_intercept": (),
        "exposure": (2*n,), "prior": (2*n,), "prior_variance": (2*n,),
    }
    if set(arrays) != set(shapes) or any(
        arrays[k].shape != shape or arrays[k].dtype.kind not in "iuf" or not np.isfinite(arrays[k]).all()
        for k, shape in shapes.items()
    ) or np.any(arrays["prior_variance"] <= 0):
        raise ValueError("Invalid dimensions or nonfinite saved state.")
    expected = center_posterior(
        arrays["raw_posterior"], arrays["raw_covariance"], arrays["raw_intercept"].item(),
        arrays["exposure"],
    )
    for name, value in zip(("posterior", "covariance", "intercept"), expected, strict=True):
        if not np.allclose(arrays[name], value, atol=1e-10, rtol=1e-10):
            raise ValueError(f"Saved {name} disagrees with raw posterior centering.")
    for i, side in enumerate(("offensive", "defensive")):
        block = slice(i*n, (i+1)*n)
        if (not np.array_equal(ordered[f"{side}_rapm"], arrays["posterior"][block])
                or not np.array_equal(ordered[f"{side}_possessions"], arrays["exposure"][block])):
            raise ValueError("Saved ratings disagree with the posterior or exposure.")


def load_artifacts(directory, *, synthetic=False):
    root = Path(directory)
    meta = read_metadata(root / "metadata.json")
    scope = "synthetic" if synthetic else "real"
    if (type(synthetic) is not bool or meta.get("is_synthetic") is not synthetic
            or meta.get("dataset_provenance") != scope or meta.get("model_version") != MODEL_VERSION
            or meta.get("coefficient_order") != ORDER
            or meta.get("prior", {}).get("feature_columns") != list(FEATURE_COLUMNS)):
        raise ValueError("Phase 4 provenance, version or feature order mismatch.")
    for filename in FILES:
        path = root / filename
        if (path.is_symlink() or not path.is_file()
                or sha256_file(path) != meta.get("sha256", {}).get(filename)):
            raise ValueError(f"Missing or invalid {filename} checksum.")
    ratings = load_cached_dataset(root / "ratings.parquet")
    sidecar = read_metadata(root / "ratings.metadata.json")
    name = "bayesian-ratings-synthetic" if synthetic else "bayesian-ratings"
    if (ratings is None or sidecar.get("is_synthetic") is not synthetic
            or sidecar["dataset"] != name or sidecar["source"] != MODEL_VERSION
            or sidecar["season"] != meta["season"] or sidecar["season_type"] != SEASON_TYPE
            or sidecar["request"].get("run_id") != meta["run_id"]
            or ratings.empty or ratings["is_synthetic"].dtype.kind != "b"):
        raise ValueError("Invalid ratings sidecar or dataset.")
    for key in ("is_synthetic", "dataset_provenance", "model_version", "observation_date", "season", "season_type"):
        if not ratings[key].eq(meta[key]).fillna(False).all():
            raise ValueError(f"Ratings disagree with the saved {key}.")
    with np.load(root / "posterior.npz", allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    _validate_state(ratings, arrays, meta)
    return ratings, arrays, meta


def save_artifacts(output_dir, ratings, arrays, metadata):
    synthetic = metadata["is_synthetic"]
    parent = Path(output_dir) / ("synthetic" if synthetic else "real")
    destination = parent / metadata["run_id"]
    if destination.exists() or destination.parent != parent:
        raise ValueError("Expected a new, unique Phase 4 run directory.")
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as staging:
        stage = Path(staging)
        path = stage / "ratings.parquet"
        if metadata_path(path).parent != stage:
            raise ValueError("Use a model output directory outside the raw and processed dataset trees.")
        sidecar = build_metadata(
            dataset="bayesian-ratings-synthetic" if synthetic else "bayesian-ratings",
            source=MODEL_VERSION, season=metadata["season"], season_type=SEASON_TYPE, frame=ratings,
            request={"run_id": metadata["run_id"]}, notes=metadata["note"],
        )
        sidecar.update(is_synthetic=synthetic, observation_date=metadata["observation_date"])
        save_dataset(ratings, path, metadata=sidecar)
        np.savez_compressed(stage / "posterior.npz", **arrays)
        manifest = {
            **metadata, "player_ids": arrays["player_ids"].tolist(), "coefficient_order": ORDER,
            "sha256": {name: sha256_file(stage / name) for name in FILES},
        }
        write_metadata(stage / "metadata.json", manifest)
        restored, state, _ = load_artifacts(stage, synthetic=synthetic)
        if not restored.equals(ratings) or any(not np.array_equal(state[k], v) for k, v in arrays.items()):
            raise RuntimeError("Phase 4 state did not round-trip exactly.")
        stage.rename(destination)
    return destination
