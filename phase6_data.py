from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bayesian_inputs import simulate_possessions
from bayesian_rapm import calculate_posterior_uncertainty
from bayesian_ratings import center_posterior
from evaluation import evaluate_rapm
from feature_builder import _snapshot, build_real_snapshot
from feature_engineering import FEATURE_COLUMNS
from matrix_builder import (create_player_index, build_design_matrix, build_target_vector,
                            build_sample_weights, filter_possessions)
from phase6_collection import checked_source, source_path
from rapm import train_rapm
from synthetic_data import synthetic_periods
from utils import (build_metadata, load_cached_dataset, metadata_path, read_metadata,
                   save_dataset, sha256_file, write_metadata)


VERSION = "courtindex-6.8.0"
COMPLETE_GAMES = {"2019-20": 1059, "2020-21": 1080}


def store_table(frame, path, scope, **context):
    meta = build_metadata(dataset=f"phase6-{path.stem}", source=VERSION, frame=frame)
    meta.update(dataset_provenance=scope, is_synthetic=scope == "synthetic", **context)
    if meta.get("season"):
        meta["season_type"] = "Regular Season"
    save_dataset(frame, path, metadata=meta)
    return sha256_file(path)


def read_table(path, scope, digest=None):
    frame = load_cached_dataset(path)
    if frame is None:
        raise ValueError(f"Missing or invalid {path}. Build the {scope} datasets first.")
    meta = read_metadata(metadata_path(path))
    if (meta.get("dataset_provenance") != scope or meta.get("source") != VERSION
            or (digest and meta["sha256"] != digest)
            or ("is_synthetic" in frame and not frame.is_synthetic.eq(scope == "synthetic").fillna(False).all())):
        raise ValueError(f"Artifact version, provenance or checksum mismatch at {path}")
    return frame


def arrays(frame):
    index = create_player_index(frame)
    return (index, build_design_matrix(frame, index), build_target_vector(frame),
            build_sample_weights(frame))


def fit_labels(frame, alpha):
    index, design, y, weights = arrays(frame)
    model = train_rapm(design, y, weights, alpha)
    size = design.shape[1]
    inverse = calculate_posterior_uncertainty(design, np.ones(size), 1., weights, alpha)[0]
    # With a free intercept, the centered ridge smoother has nonzero spectrum I - alpha A^-1.
    df = len(y) - 1 - size + alpha**2 * np.sum(inverse**2)
    if df <= 0:
        raise ValueError("Insufficient observations for a residual variance estimate")
    noise = float(weights @ (y - model.predict(design))**2 / df)
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError("Degenerate label noise estimate")
    sampling_cov = noise * (inverse - alpha * (inverse @ inverse))
    exposure = np.abs(design.T @ weights)
    _, projected, _ = center_posterior(model.raw_coef_, sampling_cov, model.raw_intercept_, exposure)
    labels = pd.DataFrame({"player_id": list(index)})
    for i, role in enumerate(("offensive", "defensive")):
        block = slice(i * len(index), (i + 1) * len(index))
        labels[f"{role}_rapm"] = model.coef_[block]
        labels[f"{role}_possessions"] = exposure[block]
        labels[f"label_{role}_variance"] = np.diag(projected)[block]
    return labels.assign(season=frame.season.iloc[0], is_synthetic=frame.is_synthetic.iloc[0]), {
        "alpha": float(alpha), "noise_variance": noise, "intercept": float(model.intercept_),
        "residual_df": float(df), "players": len(index), "matrix_nnz": design.nnz,
    }


def real_season(root, season, *, complete):
    from phase6_sources import PBP_COLUMNS, validated_possessions

    files = {}
    def read(name, layer="raw", columns=None):
        path = source_path(root, season, name, layer)
        files[name] = checked_source(path, name)["sha256"]
        return pd.read_parquet(path, columns=columns)

    games = read("game_ids", "processed")
    if complete and len(games) != COMPLETE_GAMES.get(season, 1230):
        raise ValueError(f"{season} does not contain a complete NBA regular-season schedule.")
    logs = read("normalized-game-logs", "processed")
    frame, audit = validated_possessions(
        read("phase6-possessions"), read("phase6-pbp", columns=PBP_COLUMNS), games,
        logs, read("league_game_finder"), season=season)
    audit["inputs"] = files
    if frame.empty or (complete and frame.game_id.nunique() < 0.95 * len(games)):
        raise ValueError(f"Inadequate verified game coverage for {season}: {frame.game_id.nunique()} of {len(games)}")
    snapshot = None
    if complete:
        snapshot, audit["features"] = build_real_snapshot(root, season)
    logs = logs[["player_id", "player_name", "team_abbreviation", "game_id", "game_date", "min"]].copy()
    return frame, snapshot, logs, audit


def fictional_season(period, season, seed):
    stats, tracking, _ = period
    start = pd.Timestamp(int(season[:4]), 10, 20)
    snapshot = _snapshot(stats, tracking, start, start + pd.Timedelta(days=29), synthetic=True)
    if snapshot.season.iloc[0] != season:
        raise ValueError("Synthetic seasons must be in the generated fictional calendar")
    frame, _ = simulate_possessions(snapshot, season, seed=np.random.SeedSequence([seed, int(season[:4])]))
    frame["game_id"] = season + "-" + frame["game_id"]
    frame = filter_possessions(frame)
    return frame, snapshot, None, {
        "season": season, "eligible_games": frame.game_id.nunique(),
        "eligible_possessions": len(frame), "eligible_players": len(create_player_index(frame)),
        "source": "fictional Phase 4 simulation",
    }


def prepare(root, seasons, test, *, synthetic, seed, alpha=None):
    scope = "synthetic" if synthetic else "real"
    folder = Path(root) / "processed" / "phase6" / scope
    periods = {s.season.iloc[0]: (s, t, y) for s, t, y in synthetic_periods(seed)} if synthetic else {}
    report = {"version": VERSION, "scope": scope, "test_season": test, "seed": seed, "seasons": {}}
    ids = set()
    with threadpool_limits(limits=1):
        for season in seasons:
            complete = season <= test
            if synthetic:
                frame, snapshot, logs, audit = fictional_season(periods[season], season, seed)
            else:
                frame, snapshot, logs, audit = real_season(root, season, complete=complete)
            frame = frame.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
            if frame.game_date.isna().any() or frame.game_id.isin(ids).any():
                raise ValueError("Undated observations or repeated game IDs across seasons")
            ids.update(frame.game_id.unique())
            audit["start"] = frame.game_date.min().date().isoformat()
            audit["end"] = frame.game_date.max().date().isoformat()
            tables = {"possessions": frame}
            if logs is not None:
                tables["logs"] = logs
            if complete:
                if alpha is None:
                    alpha, tuning, _, _ = evaluate_rapm(frame)
                    report["alpha_search"] = {"season": season, **tuning}
                labels, audit["rapm"] = fit_labels(frame, alpha)
                tables.update(labels=labels, features=snapshot)
                audit["missing_features"] = snapshot[list(FEATURE_COLUMNS)].isna().sum().to_dict()
                audit["snapshot_players"] = len(snapshot)
                audit["start"] = snapshot.observation_start_date.iloc[0].date().isoformat()
                audit["end"] = snapshot.observation_date.iloc[0].date().isoformat()
            audit["sha256"] = {
                key: store_table(value, folder / season / f"{key}.parquet", scope, season=season)
                for key, value in tables.items()
            }
            report["seasons"][season] = audit
            write_metadata(folder / season / "audit.json", audit)
            print(season, audit["eligible_games"], len(frame), audit["eligible_players"], flush=True)
    report["alpha"] = alpha
    write_metadata(folder / "coverage.json", report)
    return report


class Panel:
    def __init__(self, root, *, synthetic, test, seasons, seed):
        self.scope = "synthetic" if synthetic else "real"
        self.synthetic = synthetic
        self.test = test
        self.seed = seed
        self.folder = Path(root) / "processed" / "phase6" / self.scope
        manifest = self.folder / "coverage.json"
        if not manifest.is_file():
            raise ValueError(f"Run prepare --{self.scope} to create {manifest}")
        self.coverage = read_metadata(manifest)
        self.digest = sha256_file(manifest)
        self.audit = self.coverage["seasons"]
        if (self.coverage["scope"] != self.scope or self.coverage["version"] != VERSION
                or test != self.coverage["test_season"] or sorted(self.audit) != seasons
                or (synthetic and seed != self.coverage["seed"])):
            raise ValueError("Coverage manifest differs from configuration. Run prepare again.")
        self.dates = {s: (pd.Timestamp(a["start"]), pd.Timestamp(a["end"])) for s, a in self.audit.items()}
        if any(self.dates[a][1] >= self.dates[b][0] for a, b in zip(seasons, seasons[1:])):
            raise ValueError("Overlapping seasonal observations")
        self.seasons = seasons
        self.validation = seasons[seasons.index(test) - 1]

    def read(self, season, name):
        return read_table(self.folder / season / f"{name}.parquet", self.scope,
                          self.audit[season]["sha256"][name])
