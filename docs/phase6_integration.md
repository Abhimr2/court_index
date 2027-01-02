# Phase 6.8 integration guide

Court Index now has one regular-season path from NBA records to player estimates. The [validation report](phase6_validation_report.md) gives measured results. The [model methodology](model_methodology.md) explains the math, the [data dictionary](data_dictionary.md) lists fields and the [rating guide](rating_methodology.md) explains the scale. All paths below are relative to the repository root.

## Reproduce the historical experiment

The verified environment was the existing macOS arm64 Python 3.14.6 virtual environment. Use the dependencies in `requirements.txt`. The following steps preserve the distinction between network collection, offline fitting and testing.

```bash
.venv/bin/python -m pip check
.venv/bin/python phase6.py collect --real --start-season 2016-17 --end-season 2026-27
.venv/bin/python phase6.py prepare --real
.venv/bin/python phase6.py audit --real
.venv/bin/python phase6.py train --real
.venv/bin/python phase6.py evaluate --real
.venv/bin/python phase6.py ablate --real
.venv/bin/python phase6.py ratings --real
.venv/bin/python -m pytest -q -m "not live"
.venv/bin/python benchmark_dynamic.py --players 650 --rows 450 --block-size 256 --repeats 2
```

The defaults for the historical run are `--start-season 2016-17 --end-season 2026-27 --test-season 2025-26 --seed 42`. The prior season is the dynamic validation period. `evaluate` generates and scores every ablation and writes checkpoints. `ablate` independently recomputes the same comparisons from the saved ledger. The last command is a controlled computational benchmark with fictional inputs. The tests skip live endpoint probes and run the real two-game check whenever the matching cache exists.

```bash
# Complete offline run using existing downloads
.venv/bin/python phase6.py run --real

# Complete run including missing downloads
.venv/bin/python phase6.py run --real --collect

# Refresh the last season and fill any earlier cache gaps
.venv/bin/python phase6.py update --real --start-season 2026-27 --end-season 2026-27 --test-season 2026-27

# Use separate fictional artifacts for development
.venv/bin/python phase6.py run --synthetic
```

An update refreshes the requested final season at the source's native granularity. The archives ship a complete file per season. Run `run --real` after collection to rebuild downstream results against the new hashes. Frozen inputs give the same reference for a fixed experiment. Historical provider revisions can alter the reference and create a new output directory. Keep a copy of the original raw files, sidecars and model/report directories if you need to reproduce a specific vintage. Upstream files on the archive's main branch and NBA Stats results can change.

## Configuration and failure behavior

- Use consecutive seasons. The full comparison needs at least seven seasons through the test to support earlier out-of-sample scales. Only one subsequent update season is supported. Completed schedules must have 1,230 games, except 2019–20 with 1,059 and 2020–21 with 1,080. The preparation guard requires eligible possessions in at least 95% of a completed schedule. This is a coverage check, with no guarantee against selection bias.
- Use `--data-dir`, `--models-dir`, `--reports-dir` and `--ratings-dir` to isolate an experiment. Keep model and report roots outside the Phase 1 raw and processed trees. Use the same roots, dates and seed across commands. The manifest and the selection file bind them together. A partial run or mismatched checksum fails on reuse.
- Pass a JSON file using `--config path.json`. Omit a key to use the historical search. `alpha` sets the season-label penalty during preparation. `grids` configures the three statistical searches during training. `dynamic_grid` supplies a list of complete dynamic candidates in per-day and squared per-100 units. `bootstrap` controls paired game draws. The following example is a small custom experiment. The published run used defaults.
- Synthetic mode defaults to seven fictional seasons through 2022–23. Its roster generator covers 2016–17 through 2024–25. Each season gets its own deterministic random stream and season-prefixed game keys. No NBA collection or historical inference occurs. Synthetic names, franchise labels and official playing time remain empty.

```json
{
  "alpha": 10000,
  "bootstrap": 250,
  "grids": {
    "ridge": {"regressor__alpha": [1, 100]},
    "tree": {"regressor__max_depth": [3, 6]},
    "lgbm": {"regressor__n_estimators": [50, 120], "regressor__num_leaves": [7, 15]}
  },
  "dynamic_grid": [
    {"offensive_process_variance": 0.001, "defensive_process_variance": 0.0005,
     "noise_variance": 12000, "aging_strength": 0.5, "inactivity_strength": 0.25},
    {"offensive_process_variance": 0.01, "defensive_process_variance": 0.005,
     "noise_variance": 17000, "aging_strength": 1.0, "inactivity_strength": 1.0}
  ]
}
```

## How the pieces fit

1. **Download and validate.** `phase6_collection.py` reuses Phase 1 NBA Stats calls and the existing atomic cache, rate limiter, transient retries and checksums. It budgets up to 80 MiB per missing season for source collection. Leave additional room for processing and models. Interrupted runs reuse verified files. Inspect `data/metadata/phase6/` for collection problems and `data/processed/phase6/real/<season>/audit.json` for game IDs rejected at validation.
2. **Build the panel.** `phase6_sources.py` checks archived event links, team scores, box totals, substitutions, on-court roles and dated membership. `phase6_data.py` calls the existing feature and matrix builders, fits one two-way RAPM per completed season and estimates label sampling variance. `coverage.json` and per-table sidecars record source and prepared hashes. `audit` compares the eligible sample with the provider's counted possessions.
3. **Train on past outcomes.** `phase6_statistical.py` builds expanding player-season panels. It keeps every role's winning pipeline and each tuned candidate in `models/phase6/statistical/real/<target-season>/`. The test forecasts are written to `pending.parquet` before test labels are loaded for scoring. Prior scales use strictly earlier scored forecasts. `phase6_experiment.Origin` initializes a raw Bayesian state from those priors and the following completed season. See `models/phase6/real/bayesian/<likelihood-season>/`.
4. **Select and evaluate.** `phase6_dynamic.py` groups repeated lineup designs within each day, scores every observation before assimilation and updates in bounded blocks. The validation winner, search results and parameters are in `models/phase6/real/selection.json`. `phase6_metrics.py` aggregates one common forecast ledger into distinct tasks. `reports/phase6/real/` holds `validation` and `test` in JSON and Parquet, plus `selection_bias.json`, `ablations.json` and `ratings.json`. `test.json` also links to round-trip-verified Phase 5 checkpoints in `models/phase6/dynamic/real/`.
5. **Rate players.** `phase6_ratings.py` reuses the fixed historical reference. It reports month-end and latest available snapshots from the full dynamic filter, regardless of the separate scoring-model comparison. Exposure eligibility resets each season. The posterior retains earlier information. Post-test games update the saved state without replaying the test likelihood. The reference hash identifies `outputs/ratings/real/<reference-prefix>/`.

## Read the results in Python

```python
from pathlib import Path
import pandas as pd
from dynamic_artifacts import load_checkpoint
from statistical_inference import load_bundle
from utils import read_metadata

root = Path("reports/phase6/real")
test = read_metadata(root / "test.json")
paths = read_metadata(root / "ratings.json")
latest = pd.read_csv(paths["latest"])
print(latest.loc[~latest.is_provisional].nsmallest(25, "overall_rank")[
    ["overall_rank", "player_name", "team", "overall_rating", "total_rapm", "total_std"]
])
history = pd.read_parquet(paths["parquet"])
state, snapshots, metadata = load_checkpoint(test["checkpoints"]["2025-26"])
offense, defense, model_info = load_bundle("models/phase6/statistical/real/2025-26")
print(test["pooled"][test["selected"]])
print(test["player_test"]["metrics"]["selected"])
```

Only load trusted local joblib files. Use `model_info["feature_columns"]` in the exact saved order. The selected player pipelines predict a subsequent season's RAPM from a completed snapshot. Player IDs, names, cutoffs and future labels stay outside the predictors. To generate priors programmatically, use `statistical_inference.predict_priors(snapshot, model_dir)` on a verified Phase 3 snapshot. The Phase 6 historical driver checks the target season and observation cutoff before applying those priors.

## What changed from Phase 6.7

| Files | Integration decision or correction |
| --- | --- |
| `lineup_collection.py`, `tests/test_lineup_collection.py` | Require both official team scores before marking a reconstructed game reconciled. A partial box could previously pass. |
| `evaluation.py` | Retain converted numeric arrays, validate alignment and finite inputs, preserve whole dates, isolate validation targets, use weighted midranks and explicit undefined metrics. Pool by observations instead of averaging unequal windows. |
| `lineup_predictions.py` | Check player identity, sides and units. Preserve positive defensive impact as points prevented, apply the scoring intercept once and convert rates to expected points using exposure. |
| `uncertainty_calibration.py` | Include full covariance and measurement noise scaled by exposure. Use bounded sparse projections, validate intervals and report signed and absolute errors. |
| `ablation_testing.py` | Align comparisons, validate the reference and protect percentage calculations. A component's name alone carries no claim of improvement. |
| `rating_conversion.py` | Guard finite inputs, scale, bounds and intervals, rank on unrounded impact and count saturation without changing the original formula. |
| `phase6.py`, `phase6_collection.py`, `phase6_sources.py`, `phase6_data.py` | Explicit CLI scope, historical collection, verification and panel construction. |
| `phase6_statistical.py`, `phase6_dynamic.py`, `phase6_experiment.py` | Reuse existing estimator functions, chronological training, validation lock, prior alignment, state updates and checkpoint handoff. |
| `phase6_metrics.py`, `phase6_ratings.py` | Weighted task reports, bootstrap, fixed-reference ratings, provisional handling, stability and exports. |
| `tests/test_phase6_contracts.py`, `tests/test_phase6_sources.py`, `tests/test_phase6_statistical.py`, `tests/test_phase6_dynamic.py` | Independent equations and imports, archive corruption and real smoke checks, chronological model selection, grouping and state integrity. |
| `tests/test_phase6_metrics.py`, `tests/test_phase6_ratings.py`, `tests/test_phase6_pipeline.py` | Evaluation edge cases, ranking and reference checks, full synthetic CLI, cache recovery, dated profiles and scope separation. |
| `.gitignore`, `README.md` | Exclude model, report and rating outputs and link to the historical workflow. |
| `docs/phase6_integration.md`, `docs/phase6_validation_report.md`, `docs/model_methodology.md`, `docs/rating_methodology.md`, `docs/data_dictionary.md` | Commands and changes, measured results, model assumptions, scale definition and table schemas. |

Existing Phase 3 estimator functions, the core Bayesian solver, the dynamic state implementation and the pinned environment are preserved. Earlier synthetic tests remain part of the regression suite.
