from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bayesian_artifacts import load_artifacts
from bayesian_inputs import _fictional_snapshot, simulate_possessions
from bayesian_rapm import train_weighted_bayesian_rapm
from dynamic_artifacts import MODEL_VERSION
from dynamic_model import initialize_state
from feature_sources import SEASON_TYPE
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import (
    build_design_matrix, build_sample_weights, build_target_vector, create_player_index,
    filter_possessions,
)
from train import _check_schedule, _player_directory, load_possessions
from utils import dataset_path, load_cached_dataset, metadata_path, read_metadata, sha256_file


@dataclass
class DynamicInputs:
    initial: dict
    arrays: dict
    phase4: dict
    evidence: pd.DataFrame
    development: list
    validation: list
    test: list
    birth_dates: dict
    entrant_variance: float
    source: dict


def _extension(truth, last_day, season, seed):
    rng = np.random.default_rng(seed)
    roster = np.r_[truth.index.to_numpy(dtype=int), 99_000_003]
    effects = np.vstack([truth.to_numpy(), rng.normal(size=2)])
    teams = np.arange(36).reshape(4, 9)
    games = []
    rows = np.arange(200)
    side = rows % 2
    for day in range(12):
        # Evolving fictional abilities are independent of the filter's fitted parameters.
        effects += rng.normal(0, [0.32, 0.24], size=effects.shape)
        date = last_day + pd.Timedelta(days=9 * (day + 1))
        for game, pair in enumerate(rng.permutation(4).reshape(2, 2)):
            lineups = []
            for team in pair:
                pool = teams[team]
                if team == 0 and day < 10:
                    pool = pool[1:]
                if team == 1 and day >= 6:
                    pool = np.r_[pool, 36]
                choices = rng.random((len(rows), len(pool))).argsort(axis=1)[:, :5]
                lineups.append(pool[choices])
            off = np.where(side[:, None] == 0, *lineups)
            defense = np.where(side[:, None] == 1, *lineups)
            impact = effects[off, 0].sum(axis=1) - effects[defense, 1].sum(axis=1)
            points = rng.binomial(3, (110 + impact) / 300)
            games.append(pd.DataFrame(roster[np.column_stack((off, defense))], columns=PLAYER_COLUMNS).assign(
                game_date=date, game_id=f"dynamic-{day:02d}-{game}", season=season, season_type=SEASON_TYPE,
                is_synthetic=True, offensive_team_id=pair[side] + 1, defensive_team_id=pair[1-side] + 1,
                observation_id=rows, possession_id=rows, valid=True, observation_type="possession",
                points=points, possessions=1,
            ))
    return pd.concat(games, ignore_index=True)


def _synthetic_frame(meta, seed):
    prior = meta["prior"]
    snapshot = _fictional_snapshot(prior["season"], prior["snapshot"]["seed"])
    replay, truth = simulate_possessions(snapshot, meta["season"], seed=meta["possession_coverage"]["seed"])
    extension = _extension(truth, replay.game_date.max(), meta["season"], seed)
    # Earlier fictional ages are anchored at the prior snapshot. Birthdays are illustrative.
    anchor = pd.Timestamp(prior["observation_date"])
    births = {int(pid): (anchor - pd.DateOffset(years=int(age)) - pd.Timedelta(days=int(pid) % 365)).date()
              for pid, age in zip(snapshot.player_id, snapshot.age, strict=True) if pd.notna(age)}
    return filter_possessions(pd.concat([replay, extension], ignore_index=True)), births


def _real_frame(meta, data_dir):
    season = meta["season"]
    raw, coverage = load_possessions(data_dir, season, SEASON_TYPE)
    if (("is_synthetic" in raw and not raw["is_synthetic"].eq(False).fillna(False).all())
            or ("dataset_provenance" in raw and not raw["dataset_provenance"].eq("real").fillna(False).all())):
        raise ValueError("Unexpected synthetic possessions for a real checkpoint.")
    directory, player_source = _player_directory(data_dir)
    frame = filter_possessions(raw.assign(is_synthetic=False), valid_player_ids=directory.index)
    _check_schedule(frame, data_dir, season, SEASON_TYPE, coverage)
    saved = meta["possession_coverage"]
    if (coverage.get("game_coverage_fraction") != 1 or not coverage.get("source_sha256")
            or saved.get("player_directory") != player_source
            or coverage["source_sha256"] != saved.get("source_sha256")
            or coverage["schedule_sha256"] != saved.get("schedule_sha256")):
        raise ValueError("Real possession and schedule hashes must match the verified Phase 4 run.")
    scope = dict(season=season, season_type=SEASON_TYPE)
    folder = dataset_path(data_dir, "processed", "possessions", **scope).parent
    paths = [folder / name for name in coverage["source_sha256"]]
    paths.append(dataset_path(data_dir, "processed", "game_ids", **scope))
    for path in paths:
        source = read_metadata(metadata_path(path))
        if source.get("is_synthetic", False) is not False or source.get("dataset_provenance", "real") != "real":
            raise ValueError("Real input source provenance mismatch.")
    return frame


def _birth_dates(path, cutoff):
    if path is None:
        return {}
    frame = load_cached_dataset(path, required_columns=["player_id", "birth_date", "available_date"])
    if frame is None:
        raise ValueError("Missing or invalid birth date cache.")
    meta = read_metadata(metadata_path(path))
    if (meta.get("dataset") != "player-birth-dates" or meta.get("is_synthetic") is not False
            or meta.get("dataset_provenance", "real") != "real"
            or ("dataset_provenance" in frame and not frame["dataset_provenance"].eq("real").fillna(False).all())
            or ("is_synthetic" in frame and not frame["is_synthetic"].eq(False).fillna(False).all())):
        raise ValueError("Birth dates must come from a real player-birth-dates cache.")
    ids = frame["player_id"]
    born, available = (pd.to_datetime(frame[key], errors="coerce") for key in ("birth_date", "available_date"))
    if (not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or (ids <= 0).any() or ids.duplicated().any()
            or available.isna().any() or (born.isna() & frame["birth_date"].notna()).any()
            or born.dt.tz is not None or available.dt.tz is not None or (born > available).any()):
        raise ValueError("Expected unique player IDs and valid, dated birth records.")
    known = born.notna() & (available <= cutoff)
    return dict(zip(ids[known], born[known].dt.date, strict=True))


def observation_ids(frame):
    if frame[["game_id", "observation_id", "possession_id"]].isna().any().any():
        raise ValueError("Missing observation identifiers.")
    if (frame.duplicated(["game_id", "observation_id"]).any()
            or frame.duplicated(["game_id", "possession_id"]).any()):
        raise ValueError("Duplicate observation or possession.")
    return tuple(frame["game_id"].astype(str) + "/" + frame["possession_id"].astype(str))


def initialize_from_phase4(arrays, meta, past):
    index = {int(pid): i for i, pid in enumerate(arrays["player_ids"])}
    state = initialize_state(index, arrays["raw_posterior"], arrays["raw_covariance"],
                             meta["observation_date"], intercept=arrays["raw_intercept"].item())
    if (past.empty or past.game_date.max() != state["date"] or set(create_player_index(past)) != set(index)
            or not past["is_synthetic"].eq(meta["is_synthetic"]).fillna(False).all()
            or len(past) != meta["periods"]["development"]["rows"]):
        raise ValueError("Phase 4 evidence, provenance or observation cutoff mismatch.")
    X = build_design_matrix(past, index)
    weights = build_sample_weights(past)
    exposure = np.abs(X.T @ weights)
    if not np.array_equal(exposure, arrays["exposure"]):
        raise ValueError("Phase 4 exposure mismatch.")
    # Verify that the reconstructed possession history really produced this posterior.
    mean, intercept = train_weighted_bayesian_rapm(
        X, build_target_vector(past), arrays["prior"], arrays["prior_variance"], weights,
        meta["searches"]["varying"]["alpha"],
    )
    if (not np.allclose(mean, state["mean"], rtol=1e-7, atol=1e-7)
            or not np.isclose(intercept, state["intercept"], rtol=1e-9, atol=1e-8)):
        raise ValueError("Replayed evidence disagrees with the fitted Phase 4 state.")
    last = {}
    for day, group in past.groupby("game_date", sort=True):
        last.update(dict.fromkeys(create_player_index(group), day))
    state.update(
        exposure=exposure, last_played_dates=last, processed_ids=frozenset(observation_ids(past)),
        is_synthetic=meta["is_synthetic"], dataset_provenance=meta["dataset_provenance"],
        model_version=MODEL_VERSION, season=meta["season"], phase4_cutoff=meta["observation_date"],
    )
    return state


def build_batches(frame, initial):
    if (frame.empty or frame["game_date"].isna().any() or frame["game_date"].min() <= initial["date"]
            or frame.groupby("game_id")["game_date"].nunique().gt(1).any()
            or not frame["is_synthetic"].eq(initial["is_synthetic"]).fillna(False).all()
            or not frame["season"].eq(initial["season"]).fillna(False).all()
            or not frame["season_type"].eq(SEASON_TYPE).fillna(False).all()):
        raise ValueError("Require later, consistently dated possessions from the same season and provenance.")
    if not initial["processed_ids"].isdisjoint(observation_ids(frame)):
        raise ValueError("Duplicate previously processed observations.")
    index = initial["player_index"].copy()
    batches = []
    for day, group in frame.groupby("game_date", sort=True):
        for player in sorted(create_player_index(group).keys() - index.keys()):
            index[player] = len(index)
        batches.append({
            "date": day, "player_index": index.copy(), "observation_ids": observation_ids(group),
            "H": build_design_matrix(group, index), "y": build_target_vector(group),
            "weights": build_sample_weights(group), "is_synthetic": initial["is_synthetic"],
        })
    return batches


def load_dynamic_inputs(phase4_dir, *, synthetic, data_dir=Path("data"), seed=43, birth_dates=None):
    path = Path(phase4_dir)
    _, arrays, meta = load_artifacts(path, synthetic=synthetic)
    cutoff = pd.Timestamp(meta["observation_date"])
    if synthetic:
        if birth_dates is not None:
            raise ValueError("External birth dates cannot be used in synthetic mode.")
        frame, births = _synthetic_frame(meta, seed)
    else:
        frame = _real_frame(meta, Path(data_dir))
        births = _birth_dates(birth_dates, cutoff)
    frame = frame.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
    if frame.groupby("game_id")["game_date"].nunique().gt(1).any():
        raise ValueError("A game crosses observation dates.")
    past = frame.loc[frame.game_date <= cutoff]
    initial = initialize_from_phase4(arrays, meta, past)
    batches = build_batches(frame.loc[frame.game_date > cutoff], initial)
    if len(batches) < 3:
        raise ValueError("Need at least three complete observation dates after the Phase 4 cutoff.")
    size = len(batches) // 3
    development, validation, test = batches[:-2*size], batches[-2*size:-size], batches[-size:]
    evidence = frame.loc[frame.game_date < test[0]["date"]]
    source = {
        "phase4_run": meta["run_id"], "phase4_version": meta["model_version"],
        "phase4_manifest_sha256": sha256_file(path / "metadata.json"),
        "simulation_seed": seed if synthetic else None,
        "birth_dates_sha256": sha256_file(birth_dates) if birth_dates is not None else None,
    }
    prior_variance = meta["prior_variance_multiplier"] * meta["prior_scales"]["missing_std"] ** 2
    return DynamicInputs(initial, arrays, meta, evidence, development, validation, test, births,
                         prior_variance, source)
