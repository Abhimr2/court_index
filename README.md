# CourtIndex

CourtIndex estimates NBA player impact from reconstructed possessions. Phase 1 collects and validates the data. Phase 2 fits offensive and defensive regularized adjusted plus-minus (RAPM), evaluates it on later games, and converts total impact to a provisional 40–99 rating.

Phase 3 forecasts next-season offensive and defensive RAPM from player statistics. Phase 4 uses those forecasts as priors for later lineup evidence. Phase 5 tracks player impact over time and preserves covariance across players.

## Phase 6.8 historical NBA pipeline

The [historical validation report](docs/phase6_validation_report.md) covers **2,257,835 eligible possessions in 12,472 regular-season games** from October 2016 through December 30, 2026. Model selection uses 2024–25. The held-out benchmark covers all 1,230 games in 2025–26. The following partial season updates the ratings separately. Eligibility filters disproportionately exclude free throws, so the scoring results describe the verified subset.

From the repository root with the environment below, use

```bash
.venv/bin/python phase6.py collect --real
.venv/bin/python phase6.py run --real
.venv/bin/python phase6.py run --synthetic
.venv/bin/python -m pytest -q -m "not live"
```

Only collection and explicit updates need network access. The real run requires verified local inputs. Check `reports/phase6/real/ratings.json` for the latest CSV, historical Parquet and reference distribution paths. Treat the exported ratings as research estimates. Earlier reports describe the data available when those phases were developed.

See the [integration guide](docs/phase6_integration.md), [model methodology](docs/model_methodology.md), [rating methodology](docs/rating_methodology.md) and [data dictionary](docs/data_dictionary.md).

## What Phase 1 collects

- Historical/current player and current-franchise reference data
- Traditional and advanced season statistics
- Player game logs
- Supplementary tracking and hustle measures
- Game IDs, play-by-play, and box scores
- Auditable, ten-player possession observations for RAPM

The official NBA Stats interfaces accessed through `nba_api` are the primary source. Recent games can use the NBA Live feed for its explicit possession and substitution fields; Stats V3 is the historical fallback. Source provenance and collection completeness are saved with every dataset.

## Setup

Use Python 3.12 or newer for the pinned scientific packages. The local test run used Python 3.14.6. Update the existing environment with

```bash
.venv/bin/python -m pip install -r requirements.txt
```

For a new environment, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

NBA endpoints can be slow or temporarily unavailable. CourtIndex paces uncached requests, uses bounded retries for transient failures, and reuses validated local caches. It does not bypass provider controls.

## Prepare Phase 3 data

The [Phase 3 data guide](docs/phase3_data_guide.md) lists all 47 predictors, date fields and next-season targets. These commands read local files or generate fictional data. Neither fits a model.

```bash
.venv/bin/python feature_builder.py --synthetic
.venv/bin/python feature_builder.py --season 2024-25
```

The original synthetic development file has 2,520 player-period rows with mock next-season outcomes. The standalone 2024–25 snapshot has 569 players. The legacy training builder requires a verified Phase 2 export from the following season. The Phase 6 entry point above constructs its own subsequent-season RAPM labels with the same sparse estimator.

## Train and use the Phase 3 statistical models

Run from the repository root after installing the dependencies. The training command selects a separate winner for each side using validation MAE. It writes a new directory with both pipelines, `metadata.json` and `explanations.json`. The JSON summary includes the new directory path.

```bash
source .venv/bin/activate
python train_statistical.py --synthetic
```

Copy the printed `model_dir` into `MODEL_DIR`, then run inference.

```bash
MODEL_DIR="models/phase3/synthetic/REPLACE_WITH_RUN_ID"
python statistical_inference.py --synthetic \
  --model-dir "$MODEL_DIR" \
  --input data/processed/phase3-synthetic/phase3-synthetic.parquet \
  --output data/processed/statistical-priors-synthetic/statistical-priors-synthetic.parquet
```

The CLI skips cutoffs before the saved pair's last training label became available. Synthetic inference requires `--synthetic` and matching fictional data. Output contains point estimates and provenance. No NBA ratings or prior variances are generated.

For real data, first build a labeled panel with `feature_builder.py --training-seasons` and matching Phase 2 inputs for each subsequent season. Then use `python train_statistical.py --real`. The default split reserves one whole season for validation and two for testing. It needs at least four labeled observation seasons. Use `--validation-seasons` and `--test-seasons` to change the counts. The real feature snapshot alone cannot train these models.

Use `--n-jobs` for parallel searches, `--permutation-repeats` for validation shuffles and `--shap` for a sampled explanation if the optional `shap` package is installed. The default run needs no SHAP dependency. Only load joblib files you trust.

See the [walkthrough](docs/phase3_walkthrough.md), [architecture](docs/phase3_architecture.md) and [validation report](docs/phase3_validation_report.md) for the Python API, measured errors, multicollinearity and limitations.

## Run Phase 4 Bayesian RAPM

Use the trusted Phase 3 model directory from the preceding step. The following command runs offline. It rebuilds the full fictional roster as of the prior cutoff and simulates 12,000 later possessions. No separate prior export is needed.

```bash
python train_bayesian.py --synthetic --model-dir "$MODEL_DIR" --season 2024-25 --seed 42
```

CourtIndex tunes three regression penalties independently by weighted validation RMSE. It compares all three models with a league scoring baseline on the same later dates. The saved varying-prior model uses training and validation possessions through the development cutoff. A test-only debut never enters the saved roster.

The command prints a new `model_dir` under `models/phase4/synthetic/`. Each run contains `metadata.json`, `posterior.npz`, `ratings.parquet` and its cache sidecar. To read a run in Python, use `bayesian_artifacts.load_artifacts(path, synthetic=True)`. The default loader accepts real runs only.

Real mode requires a genuine Phase 3 pair, a verified earlier snapshot, complete possession coverage and earlier out-of-sample forecast errors with label-error variances. The [walkthrough](docs/phase4_walkthrough.md) gives the commands and exact schema. The [architecture](docs/phase4_architecture.md) explains the Gaussian assumptions, role centering, covariance and static Phase 5 input.

## Run Phase 5 dynamic ratings

From the repository root, set `P4` to the verified Phase 4 model directory. The example below uses the local synthetic run. On a fresh checkout, use the `model_dir` printed by the preceding step.

```bash
source .venv/bin/activate
P4=models/phase4/synthetic/20261229T211618011698Z
python train_dynamic.py --synthetic --phase4-dir "$P4" --seed 43
```

The printed `checkpoint_dir` contains the raw filter state, historical centered ratings, cache sidecar and experiment metadata. Pass `--checkpoint-every 2` to save at validation end and every two test dates. Resume with the same Phase 4 bundle and `--resume CHECKPOINT_DIR`. A complete checkpoint returns the stored summary.

Use `dynamic_artifacts.load_checkpoint(path, synthetic=True)` to read a fictional checkpoint. The [walkthrough](docs/phase5_walkthrough.md) demonstrates loading the historical table and forecasting a week ahead. The real workflow requires a verified real Phase 4 posterior, the same underlying possession evidence and later dated games. No data collection runs during training.

## Train Phase 2 RAPM from the local cache

From the repository root, activate the environment and train offline.

```bash
source .venv/bin/activate
python train.py --season 2024-25
```

The CLI prints a JSON summary with coverage, exclusions, selected penalty, held-out metrics and output paths. A normal run writes the following files under the selected data root.

| File | Contents |
|---|---|
| `processed/player-ratings/2024_25/regular_season/player-ratings.csv` | Descriptive season estimates, player names, possession counts, quality flags and ranks |
| `metadata/player-ratings/2024_25/regular_season/player-ratings.metadata.json` | Phase 1 sidecar with dimensions, scope and CSV hash |
| `metadata/rapm-model/2024_25/regular_season/rapm-model.json` | Held-out and descriptive fits, data provenance, evaluation, rating anchors and software versions |

With fewer than 30 eligible games, 3,000 eligible observations or three distinct dates, the CLI automatically adds `-smoke` to both dataset names and filenames and flags every estimate as `insufficient_data`. These cutoffs are display safeguards. Clearing them does not establish reliability. Fewer than three dates also skips held-out evaluation. A flat validation search uses a documented fallback of 1,000.

```bash
python train.py --help
python train.py --season 2024-25 --alpha 1000
python train.py --season 2024-25 --data-dir data
python train.py --season 2024-25 --smoke-test
python -m pytest -q
```

Use `--alpha` to fix the penalty, `--data-dir` to change both input and output roots, and `--smoke-test` to force separate diagnostic files. Each run replaces the previous artifacts for the same scope and mode. See the [code walkthrough](docs/phase2_walkthrough.md) for a real possession and model reload example, and the [Phase 2 architecture](docs/phase2_architecture.md) for mathematical and data contracts.

## Collect Phase 1 data

To resume the full season when ready for a lengthy network job, run the following command without `--refresh`. The collector reuses validated per-game caches. Rerun training after collection.

```bash
python main.py --season 2024-25 --dataset possessions
```

The completed 2024-25 season is the default development target. Examples:

```bash
.venv/bin/python main.py --season 2024-25 --dataset players
.venv/bin/python main.py --season 2024-25 --dataset teams
.venv/bin/python main.py --season 2024-25 --dataset traditional
.venv/bin/python main.py --season 2024-25 --dataset advanced
.venv/bin/python main.py --season 2024-25 --dataset game-logs
.venv/bin/python main.py --season 2024-25 --dataset possessions --limit-games 5
.venv/bin/python main.py --season 2024-25 --dataset possessions --game-id 0022400061
.venv/bin/python main.py --season 2024-25 --dataset processed
.venv/bin/python main.py --season 2024-25 --dataset all --limit-games 5
```

Use `--season-type Playoffs` for postseason data, `--refresh` to bypass a valid cache, and `--data-dir PATH` to choose another storage root. `--dataset processed` transforms already-cached traditional, advanced, and game-log data without a network request. `--validate-only` reads existing artifacts without contacting NBA services. `--timeout`, `--max-retries`, `--pace`, and `--log-level` control reliability and diagnostics. Run `python main.py --help` for the implemented dataset names and all options.

Tracking datasets are collected explicitly because their coverage is narrower:

```bash
.venv/bin/python main.py --season 2024-25 --dataset catch-shoot
.venv/bin/python main.py --season 2024-25 --dataset passing
.venv/bin/python main.py --season 2024-25 --dataset hustle
```

## Data layout

```text
data/
├── raw/          # provider-faithful endpoint tables and per-game inputs
├── processed/    # canonical snake_case tables and validated possessions
└── metadata/     # provenance, hashes, completeness, manifests, warnings
```

Small static tables use CSV. Larger statistics, logs, play-by-play, box-score, and possession tables use Parquet. Processed player outputs are named `player-stats`, `player-team-stats`, and `normalized-game-logs`, so their metadata cannot collide with raw sources. Writes are atomic. Per-game files make a season collection resumable without re-downloading successful games.

Raw data is never overwritten by preprocessing. Metadata records the source, retrieval time, season, season type, schema version, request parameters, dimensions, completeness, content hash, and notes. Generated data is intentionally ignored by Git.

## Data-quality rules

- IDs, not names, are used for joins.
- Game IDs remain strings so leading zeroes are preserved.
- Missing values are reported and are not automatically changed to zero.
- Traded players' whole-season totals are not mixed with team-specific records.
- Dates are retained for chronological splits; full-season values must not leak into earlier predictions.
- A valid RAPM observation contains five unique offensive players, five unique defensive players, disjoint lineups, valid team/player IDs, and a unique within-game identifier.
- Ambiguous or incomplete lineup evidence is flagged with an explicit reason rather than guessed.
- Reconstructed scoring is checked against official game totals.

See [the architecture](docs/architecture.md), [verified data sources](docs/data_sources.md), and [the validation report](docs/validation_report.md) for full schemas, evidence, and limitations.

## Tests

Deterministic tests use mocks and local fixtures:

```bash
.venv/bin/python -m pytest -m "not live"
```

Opt-in live checks contact external NBA services and are kept separate:

```bash
.venv/bin/python -m pytest -m live
```

The default test run must never require network access. A passing mocked suite proves parser, storage, transformation, and validation behavior; it is not evidence that every NBA endpoint or historical game is currently available.

## Known source limitations

- NBA Stats is not a versioned, guaranteed public API. Schemas and availability can change.
- Static `is_active` reflects the present, not historical season rosters.
- Meaningful player tracking begins around 2013-14; hustle coverage is considered complete only from 2016-17.
- The NBA Live play-by-play feed is useful for recent seasons but is not a 10-15-season source.
- Historical Stats V3 play-by-play lacks some explicit substitution and possession fields, so invalid observations may be excluded.
- Full-season possession collection is request-heavy. Validate a small representative sample before expanding.
- NBA.com terms restrict some uses of statistics and play-by-play. Commercial deployment requires legal/licensing review.

The current historical benchmark covers one held-out season. Broader claims require independent seasons, better coverage of substitution-heavy plays and further interval checks.
