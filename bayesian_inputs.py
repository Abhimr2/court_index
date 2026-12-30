from pathlib import Path

import numpy as np
import pandas as pd

from feature_builder import _next_season, _snapshot, build_real_snapshot
from feature_sources import SEASON_TYPE
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import filter_possessions
from statistical_inference import predict_priors
from synthetic_data import synthetic_periods
from train import _check_schedule, _player_directory, load_possessions
from utils import dataset_path, metadata_path, read_metadata, sha256_file, validate_season


def _fictional_snapshot(season, seed):
    for stats, tracking, _ in synthetic_periods(seed):
        if stats["season"].iloc[0] == season:
            year = int(season[:4])
            return _snapshot(stats, tracking, pd.Timestamp(year, 10, 20),
                             pd.Timestamp(year + 1, 4, 15), synthetic=True)
    raise ValueError(f"No fictional observation season {season} in Phase 3.")


def simulate_possessions(snapshot, season, *, seed):
    if (snapshot.empty or not pd.api.types.is_bool_dtype(snapshot["is_synthetic"])
            or not snapshot["is_synthetic"].all()
            or snapshot["is_synthetic"].isna().any() or snapshot["player_id"].min() < 90_000_000):
        raise ValueError("Simulation requires a fictional Phase 3 roster.")
    rng = np.random.default_rng(seed)
    roster = snapshot.iloc[rng.choice(len(snapshot), 36, replace=False)]
    players = roster["player_id"].to_numpy(dtype=int)
    # Two newcomers lack forecasts. Two players debut after the training cutoff.
    players[[8, 35]] = [99_000_001, 99_000_002]
    scoring = roster["pts_per_100_possessions"].to_numpy(dtype=float)
    stops = (roster["stl_per_100_possessions"] + roster["blk_per_100_possessions"]).to_numpy(dtype=float)
    signals = np.column_stack((scoring, stops))
    signals = (signals - signals.mean(axis=0)) / signals.std(axis=0)
    signals[[8, 35]] = 0
    effects = signals * [1.6, 1.3] + rng.normal(size=signals.shape)
    truth = pd.DataFrame(effects, index=players, columns=["offense", "defense"])
    games = []
    start = pd.Timestamp(int(season[:4]), 10, 20)
    rows = np.arange(200)
    for day in range(30):
        teams = rng.permutation(4).reshape(2, 2)
        for game, pair in enumerate(teams):
            lineups = []
            for team in pair:
                size = 8 if (team == 2 and day < 18) or (team == 3 and day < 24) else 9
                slots = np.argsort(rng.random((len(rows), size)), axis=1)[:, :5]
                lineups.append(9 * team + slots)
            side = rows % 2
            off = np.where(side[:, None] == 0, *lineups)
            defense = np.where(side[:, None] == 1, *lineups)
            impact = effects[off, 0].sum(axis=1) - effects[defense, 1].sum(axis=1)
            points = rng.binomial(3, (110 + impact) / 300)
            games.append(pd.DataFrame(players[np.column_stack((off, defense))], columns=PLAYER_COLUMNS).assign(
                season=season, season_type=SEASON_TYPE, is_synthetic=True,
                game_id=f"sim-{day:02d}-{game}", game_date=start + pd.Timedelta(days=day),
                offensive_team_id=pair[side] + 1, defensive_team_id=pair[1 - side] + 1,
                observation_id=rows, possession_id=rows, valid=True, observation_type="possession",
                points=points, possessions=1,
            ))
    return pd.concat(games, ignore_index=True), truth


def validate_snapshot(predictions, possessions, *, season, trained_through, synthetic):
    scope = "synthetic" if synthetic else "real"
    if predictions.empty or possessions.empty or type(synthetic) is not bool:
        raise ValueError("Require a prior snapshot and eligible possessions with an explicit mode.")
    for table in (predictions, possessions):
        flags = table["is_synthetic"]
        if (not pd.api.types.is_bool_dtype(flags) or flags.isna().any()
                or not flags.eq(synthetic).all() or not table["season_type"].eq(SEASON_TYPE).fillna(False).all()):
            raise ValueError("Mixed provenance or incompatible season type.")
    if (not predictions["dataset_provenance"].eq(scope).fillna(False).all()
            or not predictions["target_season"].eq(season).fillna(False).all()
            or not predictions["season"].map(_next_season).eq(season).all()
            or not possessions["season"].eq(season).fillna(False).all()):
        raise ValueError("Prior provenance or target season mismatch.")
    dates = pd.to_datetime(predictions["observation_date"], errors="coerce")
    updates = pd.to_datetime(possessions["game_date"], errors="coerce")
    cutoff = pd.to_datetime(trained_through, errors="coerce")
    year = int(season[:4])
    if (dates.isna().any() or dates.nunique() != 1 or updates.isna().any()
            or dates.dt.tz is not None or updates.dt.tz is not None
            or not dates.eq(dates.dt.normalize()).all() or not updates.eq(updates.dt.normalize()).all()
            or dates.iloc[0].year not in (year - 1, year)
            or not updates.dt.year.isin([year, year + 1]).all()
            or not isinstance(cutoff, pd.Timestamp) or pd.isna(cutoff) or cutoff.tz is not None
            or not cutoff <= dates.iloc[0] < updates.min()):
        raise ValueError("Require training labels by the prior cutoff and strictly later possessions.")
    if predictions["player_id"].duplicated().any():
        raise ValueError("Duplicate player in prior snapshot.")
    return dates.iloc[0].date().isoformat()


def _verify_real_sources(data_dir, season, previous, coverage, snapshot_source):
    scope = {"season_type": SEASON_TYPE}
    folder = dataset_path(data_dir, "processed", "possessions", season=season, **scope).parent
    sources = [folder / name for name in coverage["source_sha256"]]
    sources.append(dataset_path(data_dir, "processed", "game_ids", season=season, **scope))
    for name in snapshot_source["source_sha256"]:
        layer = "raw" if name in snapshot_source["tracking"] else "processed"
        sources.append(dataset_path(data_dir, layer, name, season=previous, **scope))
    for path in sources:
        meta = read_metadata(metadata_path(path))
        if meta.get("is_synthetic", False) is not False or meta.get("dataset_provenance", "real") != "real":
            raise ValueError(f"Conflicting real source provenance at {path}.")


def load_inputs(model_dir: Path, data_dir: Path, season: str, *, synthetic: bool, seed: int):
    season = validate_season(season)
    year = int(season[:4])
    previous = f"{year - 1:04d}-{year % 100:02d}"
    manifest = model_dir / "metadata.json"
    if not manifest.is_file():
        raise ValueError(f"Missing Phase 3 model metadata at {manifest}. Train a matching Phase 3 bundle first.")
    meta = read_metadata(manifest)
    if meta.get("is_synthetic") is not synthetic or type(synthetic) is not bool:
        raise ValueError("Phase 3 model provenance mismatch. Real runs require genuine historical RAPM labels.")
    if synthetic:
        source_seed = meta["source_provenance"]["seed"]
        snapshot = _fictional_snapshot(previous, source_seed)
        snapshot_source = {"generator": "synthetic_periods", "seed": source_seed}
        raw, truth = simulate_possessions(snapshot, season, seed=seed)
        coverage = {"generator": "simulate_possessions", "seed": seed}
        eligible = filter_possessions(raw)
    else:
        snapshot, snapshot_source = build_real_snapshot(data_dir, previous)
        raw, coverage = load_possessions(data_dir, season, SEASON_TYPE)
        if (("is_synthetic" in raw and not raw["is_synthetic"].eq(False).fillna(False).all())
                or ("dataset_provenance" in raw and not raw["dataset_provenance"].eq("real").fillna(False).all())):
            raise ValueError("Synthetic possessions cannot be used in real mode.")
        directory, coverage["player_directory"] = _player_directory(data_dir)
        eligible = filter_possessions(raw.assign(is_synthetic=False), valid_player_ids=directory.index)
        _check_schedule(eligible, data_dir, season, SEASON_TYPE, coverage)
        if (coverage.get("game_coverage_fraction") != 1 or eligible["game_id"].nunique() < 30
                or len(eligible) < 3000):
            raise ValueError("Real Phase 4 requires a complete verified schedule and non-smoke possessions.")
        _verify_real_sources(data_dir, season, previous, coverage, snapshot_source)
        truth = None

    # Always predict from a full earlier roster. A next-season labeled panel selects survivors.
    predictions = predict_priors(snapshot, model_dir, synthetic=synthetic, allow_missing=True)
    cutoff = validate_snapshot(predictions, eligible, season=season,
                               trained_through=meta["trained_through"], synthetic=synthetic)
    coverage["exclusions"] = eligible.attrs["exclusions"]
    provenance = {
        "model_version": meta["model_version"], "model_run": meta["run_id"],
        "model_metadata_sha256": sha256_file(manifest), "training_dataset_sha256": meta["dataset_sha256"],
        "feature_columns": meta["feature_columns"], "trained_through": meta["trained_through"],
        "observation_date": cutoff, "season": previous, "snapshot": snapshot_source,
        "predictions": len(predictions),
    }
    return eligible, predictions, truth, coverage, provenance
