from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bayesian_rapm import (build_prior_vector, build_prior_variance, calculate_posterior_uncertainty,
                           prior_availability, train_weighted_bayesian_rapm)
from dynamic_artifacts import MODEL_VERSION, load_checkpoint, report_state, save_checkpoint
from dynamic_inputs import observation_ids
from dynamic_model import initialize_state, state_to_dataframe
from evaluation import _predict, _prediction_matrix
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import build_design_matrix, create_player_index
from phase6_data import VERSION, arrays, read_table, store_table
from phase6_dynamic import forecast_without_updates, run_dynamic, tune_dynamic
from phase6_metrics import evaluate_forecasts
from phase6_ratings import fit_reference, load_reference, rate_history, save_ratings
from phase6_statistical import fit_historical_models, score_player_test
from utils import (load_cached_dataset, read_metadata, sha256_file, write_metadata,
                   _atomic_replace)


MODELS = ["baseline", "traditional", "statistical", "bayesian", "dynamic", "full"]
ABLATIONS = ["without_ml", "without_individual", "without_dynamic", "without_aging", "without_inactivity"]


def _prior_data(panel, season, directory):
    path = directory / season / "priors.parquet"
    frame = load_cached_dataset(path)
    if (frame is None or frame.empty or not frame.target_season.eq(season).all()
            or not frame.dataset_provenance.eq(panel.scope).all()
            or not frame.is_synthetic.eq(panel.synthetic).all()
            or not pd.to_datetime(frame.observation_date).lt(panel.dates[season][0]).all()):
        raise ValueError(f"Invalid, mixed or overlapping statistical prior for {season}")
    return frame


def prior_variances(index, priors, snapshot, calibration, *, common=False):
    scales = calibration.get("scales")
    if not scales:
        raise ValueError("Insufficient earlier out-of-sample history for Bayesian priors")
    if common:
        return np.repeat([scales["offensive_std"]**2, scales["defensive_std"]**2], len(index))
    variance = build_prior_variance(index, priors, **scales)
    if "previous_minutes_bands" in calibration:
        minutes = snapshot.set_index("player_id").minutes.reindex(sorted(index, key=index.get)).to_numpy(float)
        bands = np.searchsorted([500., 1500.], minutes, side="right")
        ratios = np.array([r["variance_ratio"] for r in calibration["previous_minutes_bands"]])
        known = np.tile(np.isfinite(minutes), 2) & prior_availability(index, priors)
        variance[known] *= ratios[bands].T.ravel()[known]
    return variance


class Origin:
    def __init__(self, panel, season, directory, stats):
        self.panel = panel
        self.season = season
        self.directory = directory
        i = panel.seasons.index(season)
        self.previous = previous = panel.seasons[i - 1]
        self.past = panel.read(previous, "possessions")
        self.frame = panel.read(season, "possessions")
        self.index, self.X, self.y, self.w = arrays(self.past)
        self.noise = panel.audit[previous]["rapm"]["noise_variance"]
        self.forecast = _prior_data(panel, season, directory)
        self.priors = _prior_data(panel, previous, directory)
        self.scale = stats["origins"][previous]["prior_scale"]
        self.observed = panel.read(panel.seasons[i - 2], "features")
        self.snapshot = panel.read(previous, "features").set_index("player_id")
        self.ages = self.snapshot.age.to_dict()
        if (self.past.game_date.max() >= self.frame.game_date.min()
                or self.snapshot.observation_date.max() >= self.frame.game_date.min()
                or self.observed.observation_date.max() >= self.past.game_date.min()
                or any(s >= previous for s in self.scale["target_seasons"])):
            raise ValueError("Forecast, prior calibration or likelihood overlap")
        self.last = {}
        for day, group in self.past.groupby("game_date", sort=True):
            self.last.update(dict.fromkeys(np.unique(group[PLAYER_COLUMNS].to_numpy(dtype=int)).tolist(), day))
        self.ids = frozenset(observation_ids(self.past))

    def initialize(self, variant="full", *, save_to=None):
        mean = build_prior_vector(self.index, self.priors)
        if variant == "without_ml":
            mean.fill(0.)
        variance = prior_variances(self.index, self.priors, self.observed, self.scale,
                                   common=variant == "without_individual")
        # A Gaussian prior with covariance D requires penalty sigma^2 * D^-1.
        posterior, intercept = train_weighted_bayesian_rapm(
            self.X, self.y, mean, variance, self.w, alpha=self.noise)
        covariance = calculate_posterior_uncertainty(
            self.X, variance, self.noise, self.w, alpha=self.noise)[0]
        end = self.past.game_date.max()
        state = initialize_state(self.index, posterior, covariance, end, intercept=intercept)
        state.update(exposure=np.abs(self.X.T @ self.w), last_played_dates=self.last.copy(),
                     processed_ids=self.ids, is_synthetic=self.panel.synthetic,
                     dataset_provenance=self.panel.scope, model_version=MODEL_VERSION, season=self.season,
                     phase4_cutoff=end.date().isoformat())
        if save_to:
            folder = save_to / self.previous
            path = folder / "posterior.npz"
            _atomic_replace(path, lambda p: np.savez_compressed(
                p, player_ids=np.array(list(self.index)), raw_posterior=posterior,
                raw_covariance=covariance, raw_intercept=intercept, prior=mean,
                prior_variance=variance, exposure=state["exposure"]))
            write_metadata(folder / "metadata.json", {
                "version": VERSION, "scope": self.panel.scope, "coefficient_order": ["offense", "defense"],
                "likelihood": self.previous, "as_of": state["phase4_cutoff"],
                "prior_cutoff": self.priors.observation_date.max().date().isoformat(),
                "calibration": self.scale, "noise_variance": self.noise, "alpha": self.noise,
                "players": len(self.index), "sha256": sha256_file(path),
                "missing_players": int((~prior_availability(self.index, self.priors)).reshape(2, -1).any(axis=0).sum()),
                "manifest": self.panel.digest,
            })
        return state

    def ledger(self, state):
        columns = ["season", "game_id", "game_date", "observation_id", "possession_id",
                   "offensive_team_id", "defensive_team_id", "points", "possessions",
                   "is_synthetic", *PLAYER_COLUMNS]
        frame = self.frame[columns].copy()
        frame["baseline"] = float(np.average(self.y, weights=self.w))
        X = _prediction_matrix(frame, self.index)
        labels = self.panel.read(self.previous, "labels").set_index("player_id").loc[list(self.index)]
        coefficients = labels[["offensive_rapm", "defensive_rapm"]].to_numpy().T.ravel()
        frame["traditional"] = _predict(X, coefficients, self.panel.audit[self.previous]["rapm"]["intercept"])
        frame["bayesian"] = _predict(X, state["mean"], state["intercept"])
        roster = create_player_index(frame)
        current = build_design_matrix(frame, roster)
        frame["statistical"] = frame.baseline + current @ build_prior_vector(roster, self.forecast)
        # Summarize prior-year evidence before tipoff. Players without NBA history contribute zero exposure.
        for key, values in [("prior_possessions", labels.offensive_possessions + labels.defensive_possessions),
                            ("prior_minutes", self.snapshot.minutes)]:
            prior = values.reindex(list(roster), fill_value=0.).to_numpy(dtype=float)
            frame[key] = abs(current) @ np.tile(prior, 2) / 10
        return frame


def _run_variant(origin, initial, ledger, parameters, name, *, history=False):
    start = perf_counter()
    pred, var, final, table = run_dynamic(initial, origin.frame, origin.ages, parameters, history=history)
    ledger[name] = pred
    if name in ("full", "dynamic"):
        ledger[f"{name}_variance"] = var
    seconds = perf_counter() - start
    print(origin.season, name, f"{seconds:.2f}s", flush=True)
    return final, table, {"seconds": seconds, "players": len(final["player_index"]),
                          "covariance_bytes": final["covariance"].nbytes}


def _identifier(panel):
    return {"version": VERSION, "scope": panel.scope, "manifest": panel.digest,
            "test": panel.test, "validation": panel.validation, "seed": panel.seed}


def train(panel, models, reports, *, grids=None, dynamic_grid=None, bootstrap=500):
    root = models / panel.scope
    directory = models / "statistical" / panel.scope
    report_dir = reports / panel.scope
    start = perf_counter()
    with threadpool_limits(limits=1):
        snapshots = {s: panel.read(s, "features") for s in panel.seasons if s < panel.test}
        targets = {s: panel.read(s, "labels") for s in panel.seasons if s < panel.test}
        _, _, stats = fit_historical_models(
            snapshots, targets, panel.dates, test_season=panel.test, output_dir=directory.parent,
            seed=panel.seed, synthetic=panel.synthetic, grids=grids)
        print("Fitted historical statistical models. Starting validation.", flush=True)
        origin = Origin(panel, panel.validation, directory, stats)
        initial = origin.initialize(save_to=root / "bayesian")
        reference = report_state(initial, state_to_dataframe).assign(season=origin.previous)
        ref = fit_reference(reference, cutoff=panel.dates[panel.validation][0], synthetic=panel.synthetic)
        write_metadata(root / "reference.json", ref)
        params, search = tune_dynamic(initial, origin.frame, origin.ages, origin.noise, grid=dynamic_grid)
        ledger = origin.ledger(initial)
        _run_variant(origin, initial, ledger, params, "full")
        _run_variant(origin, initial, ledger, dict(params, aging_strength=0., inactivity_strength=0.), "dynamic")
        validation = evaluate_forecasts(ledger, MODELS, seed=panel.seed, bootstrap_samples=bootstrap)
        winner = min(MODELS, key=lambda key: validation["pooled"][key]["rmse"])
        write_metadata(report_dir / "validation.json", {**_identifier(panel), **validation})
        store_table(ledger, report_dir / "validation.parquet", panel.scope)
        locked = {**_identifier(panel), "dynamic_search": search, "parameters": params,
                  "selected": winner, "criterion": "minimum validation possession RMSE",
                  "reference_id": ref["reference_id"], "alpha": panel.coverage["alpha"],
                  "bootstrap": bootstrap, "seconds": perf_counter() - start,
                  "statistical_sha256": sha256_file(directory / "statistical_report.json"),
                  "priors": {s: sha256_file(directory / s / "priors.parquet") for s in stats["origins"]}}
        write_metadata(root / "selection.json", locked)
        print("Locked validation winner", winner, flush=True)
        return locked


def _locked(panel, models):
    root = models / panel.scope
    directory = models / "statistical" / panel.scope
    selection = read_metadata(root / "selection.json")
    if (any(selection.get(k) != v for k, v in _identifier(panel).items())
            or selection["statistical_sha256"] != sha256_file(directory / "statistical_report.json")
            or any(sha256_file(directory / s / "priors.parquet") != digest
                   for s, digest in selection["priors"].items())):
        raise ValueError("Model selection and supplied history disagree. Re-run training.")
    return selection


def _save_state(panel, models, selection, state, history):
    experiment = {**_identifier(panel), "parameters": selection["parameters"],
                  "reference_id": selection["reference_id"]}
    checkpoint = save_checkpoint(models / "dynamic", state, history, {"experiment": experiment})
    return str(checkpoint.resolve())


def evaluate(panel, models, reports):
    selection = _locked(panel, models)
    directory = models / "statistical" / panel.scope
    report_dir = reports / panel.scope
    parameters = selection["parameters"]
    runtime = {}
    with threadpool_limits(limits=1):
        origin = Origin(panel, panel.test, directory, read_metadata(directory / "statistical_report.json"))
        initial = origin.initialize(save_to=models / panel.scope / "bayesian")
        ledger = origin.ledger(initial)
        state, history, runtime["full"] = _run_variant(
            origin, initial, ledger, parameters, "full", history=True)
        checkpoints = {panel.test: _save_state(panel, models, selection, state, history)}
        for name, changes in [
            ("dynamic", {"aging_strength": 0., "inactivity_strength": 0.}),
            ("without_ml", {}), ("without_individual", {}),
            ("without_aging", {"aging_strength": 0.}), ("without_inactivity", {"inactivity_strength": 0.}),
        ]:
            base = origin.initialize(name) if name in ("without_ml", "without_individual") else initial
            _, _, runtime[name] = _run_variant(origin, base, ledger, {**parameters, **changes}, name)
        ledger["without_dynamic"] = forecast_without_updates(initial, origin.frame, origin.ages, parameters)
        sha = store_table(ledger, report_dir / "test.parquet", panel.scope)
        player_report = score_player_test(panel, directory)
        report = evaluate_forecasts(ledger, MODELS + ABLATIONS, ablations=ABLATIONS, seed=panel.seed,
                                    bootstrap_samples=selection["bootstrap"])
        report.update(**_identifier(panel), selected=selection["selected"], runtime=runtime,
                      player_test=player_report, ledger_sha256=sha, checkpoints=checkpoints)
        write_metadata(report_dir / "test.json", report)
        write_metadata(report_dir / "ablations.json", {**_identifier(panel), "effects": report["ablations"],
                       "paired_intervals": report["bootstrap"].get("ablation_minus_full")})
        # Continue the held-out filter forward. No second fit on already assimilated games.
        for season in panel.seasons[panel.seasons.index(panel.test) + 1:]:
            previous = state["season"]
            ages = panel.read(previous, "features").set_index("player_id").age.to_dict()
            state = {**state, "season": season, "phase4_cutoff": state["date"].date().isoformat()}
            frame = panel.read(season, "possessions")
            _, _, state, history = run_dynamic(state, frame, ages, parameters, history=True)
            checkpoints[season] = _save_state(panel, models, selection, state, history)
            write_metadata(report_dir / "test.json", report)
        return report


def ablate(panel, models, reports):
    selection = _locked(panel, models)
    folder = reports / panel.scope
    test = read_metadata(folder / "test.json")
    if any(test[k] != v for k, v in _identifier(panel).items()):
        raise ValueError("Ablation observations are from another experiment")
    ledger = read_table(folder / "test.parquet", panel.scope, test["ledger_sha256"])
    results = evaluate_forecasts(ledger, MODELS + ABLATIONS, ablations=ABLATIONS, seed=panel.seed,
                                 bootstrap_samples=selection["bootstrap"])
    summary = {**_identifier(panel), "effects": results["ablations"],
               "paired_intervals": results["bootstrap"].get("ablation_minus_full")}
    write_metadata(folder / "ablations.json", summary)
    return summary


def _season_history(history, logs):
    baseline = history.loc[history.date == history.date.min()].set_index("player_id")
    pieces = []
    for day, block in history.loc[history.date > history.date.min()].groupby("date", sort=True):
        current = block.copy()
        for side in ("offensive", "defensive"):
            key = side + "_possessions"
            current[key] -= current.player_id.map(baseline[key]).fillna(0)
        current["total_possessions"] = current.offensive_possessions + current.defensive_possessions
        current = current.loc[current.total_possessions > 0].drop(columns=["sample_quality", "is_provisional"],
                                                                 errors="ignore")
        if logs is not None:
            past = logs.loc[logs.game_date <= day].sort_values(["game_date", "game_id"])
            if past.duplicated(["player_id", "game_id"]).any():
                raise ValueError("Duplicate player-game in rating logs")
            grouped = past.groupby("player_id", sort=False)
            profile = grouped[["player_name", "team_abbreviation"]].last().rename(columns={"team_abbreviation": "team"})
            profile["games_played"] = grouped.game_id.nunique()
            profile["minutes_played"] = grouped["min"].sum(min_count=1)
            current = current.join(profile, on="player_id", validate="one_to_one")
            if current[["player_name", "team", "games_played"]].isna().any().any():
                raise ValueError("Missing dated NBA profile for a rated player")
        pieces.append(current)
    return pd.concat(pieces, ignore_index=True)


def ratings(panel, models, reports, outputs):
    selection = _locked(panel, models)
    test = read_metadata(reports / panel.scope / "test.json")
    reference = load_reference(models / panel.scope / "reference.json", synthetic=panel.synthetic)
    if (selection["reference_id"] != reference["reference_id"]
            or any(test[k] != v for k, v in _identifier(panel).items())):
        raise ValueError("Selected experiment or frozen reference has changed")
    pieces = []
    for season in panel.seasons[panel.seasons.index(panel.test):]:
        _, history, meta = load_checkpoint(test["checkpoints"][season], synthetic=panel.synthetic)
        if (meta["season"] != season or meta["experiment"]["manifest"] != panel.digest
                or meta["experiment"]["reference_id"] != reference["reference_id"]
                or meta["experiment"]["parameters"] != selection["parameters"]):
            raise ValueError("Checkpoint does not match the requested rating experiment")
        logs = None if panel.synthetic else panel.read(season, "logs")
        pieces.append(_season_history(history, logs))
    table, summary = rate_history(pd.concat(pieces, ignore_index=True), reference, synthetic=panel.synthetic)
    directory = outputs / panel.scope / reference["reference_id"][:12]
    files = save_ratings(directory, table, reference, summary)
    latest = table.loc[table.rating_date == table.rating_date.max()].sort_values(
        ["is_provisional", "overall_rank", "player_id"], ignore_index=True)
    store_table(latest, directory / "latest.csv", panel.scope, reference_id=reference["reference_id"])
    files["latest"] = str((directory / "latest.csv").resolve())
    write_metadata(reports / panel.scope / "ratings.json", {**_identifier(panel), **files})
    print(files["latest"], flush=True)
    return summary
