# Phase 4 walkthrough

Start with the synthetic example to trace a complete Bayesian RAPM run. The [architecture](phase4_architecture.md) explains the equations and the [validation report](phase4_validation_report.md) records measured scores and limits. No real NBA model can be trained from the current four-game possession cache and unlabeled feature snapshot.

## Run the fictional example

Open a shell at the repository root and activate the environment from the [setup guide](../README.md#setup). The saved Phase 3 bundle must come from a trusted local run because it contains serialized joblib pipelines.

```bash
source .venv/bin/activate
P3=models/phase3/synthetic/20261228T232957703788Z
python train_bayesian.py --synthetic --model-dir "$P3" --season 2024-25 --seed 42
```

Generated model directories are ignored by Git. On a fresh checkout, first create a fictional panel and train Phase 3. Set `P3` to the `model_dir` printed by training before running the Phase 4 command.

```bash
python feature_builder.py --synthetic --seed 42
python train_statistical.py --synthetic
```

The Phase 3 manifest's seed reconstructs the entire previous season's fictional roster. The Phase 4 seed controls the new lineup and scoring simulation. `simulate_possessions` draws 36 participants, including two replacements without forecasts. It schedules 60 games over 30 dates and generates 200 possessions per game. Two players debut after the training period. Fictional player effects use earlier scoring, steals and blocks with random variation. Points are binomial draws with a lineup-dependent mean. The simulator's known effects enter coverage diagnostics only. The simulation is a software check with simplified scoring and rotations.

The CLI calls `train_bayesian.train_bayesian` and prints a JSON summary. Its `model_dir` is the newly published Phase 4 run. The input flag `--model-dir` points to Phase 3. The default alpha grid is `1 10 100 1000 10000 100000`. Set `--alpha-grid` before running an experiment. If test results motivate a new grid or model, reserve fresh future dates to evaluate that change.

## Inspect one update

This small example uses a toy two-column design to isolate the shrinkage calculation. Production rows always have ten players.

```python
import numpy as np
from bayesian_rapm import train_weighted_bayesian_rapm, calculate_posterior_uncertainty

X = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
y = np.array([8., 4., 8., 4.])
prior = np.array([5., 5.])
diagonal = np.array([1., 4.])
beta, intercept = train_weighted_bayesian_rapm(X, y, prior, diagonal, alpha=1.)
covariance, variance, std = calculate_posterior_uncertainty(
    X, diagonal, noise_variance=1., alpha=1.
)
print(beta, intercept, std)
```

Here a unit deviation in the second coefficient costs a quarter as much as the same deviation in the first. Its fitted value moves farther from 5. Try replacing `diagonal` with ones. Both coefficients now face the same penalty and the fit agrees with `train_bayesian_rapm`.

## Read a saved run

A new run appears under `models/phase4/synthetic/<run-id>/` or `models/phase4/real/<run-id>/`. `--output-dir` selects the base folder outside the raw and processed dataset trees. `save_artifacts` stages a run, reloads it, checks exact equality of ratings and arrays, then moves it into place. Keep these four files together.

| File | Contents |
|---|---|
| `metadata.json` | Configuration, model identity, provenance, phase cutoffs, player and feature order, validation searches, selected penalties, noise, metrics, checksums and software versions |
| `posterior.npz` | Numeric posterior arrays, intercepts, prior, exposure and ordered player IDs |
| `ratings.parquet` | Ranked player table at the end of development |
| `ratings.metadata.json` | CourtIndex dataset sidecar with schema, scope, dimensions and checksum |

Use the verified loader and explicitly opt in to a synthetic bundle. Replace `RUN_ID` with the saved run's directory name.

```python
from pathlib import Path
import numpy as np
from bayesian_artifacts import load_artifacts

run = Path("models/phase4/synthetic/RUN_ID")
ratings, arrays, metadata = load_artifacts(run, synthetic=True)
print(metadata["prior"]["observation_date"], metadata["observation_date"])
print(metadata["searches"]["varying"]["alpha"], metadata["noise_variance"])
print(metadata["test_metrics"], metadata["intervals"]["test_predictive"])
print(ratings[["player_id", "total_rapm", "lower_bound", "upper_bound",
               "overall_rating", "observation_date", "is_synthetic"]].head())

row = ratings.iloc[0]
n = len(arrays["player_ids"])
i = int(row["player_index"])
slots = [i, n + i]
assert arrays["player_ids"][i] == row["player_id"]
means = arrays["posterior"][slots]
block = arrays["covariance"][np.ix_(slots, slots)]
np.testing.assert_allclose(means.sum(), row["total_rapm"])
np.testing.assert_allclose(block.sum(), row["total_std"] ** 2)
```

The first row is the highest ranked player. Their coefficient position comes from `player_index`, which can differ from rank. The two off-diagonal entries in `block` are the same offense–defense covariance. Adding all four entries recovers total variance.

| Array | Shape and meaning |
|---|---|
| `player_ids` | N player IDs in fitted design order |
| `posterior`, `raw_posterior` | 2N centered and original coefficient means in offense-then-defense order |
| `covariance`, `raw_covariance` | 2N × 2N matrices aligned with those means |
| `intercept`, `raw_intercept` | Scalar scoring intercept in each coordinate system |
| `prior`, `prior_variance` | 2N input means and diagonal of D before scaling by noise variance divided by α |
| `exposure` | 2N positive or zero possession counts in the same role order |

Read `offensive_rapm` and `defensive_rapm` as points added and points prevented per 100 possessions. `offensive_std`, `defensive_std` and `total_std` describe posterior spread on that scale. `lower_bound` and `upper_bound` are 95% bounds for total RAPM. `overall_rating` applies the Phase 2 curve to the mean total. `offensive_prior_available` and `defensive_prior_available` indicate usable forecasts by side. `prior_available` requires both. Retain the side-specific and total possession counts, `sample_quality`, `dataset_provenance`, `model_version` and `is_synthetic` when passing ratings downstream.

The [Phase 5 walkthrough](phase5_walkthrough.md) shows how to use this same directory for dated updates, checkpoints and forecasts. It reproduces the centered Phase 4 ratings at the starting cutoff.

## Prepare a genuine run

Use this template only after assembling the required historical inputs. `--season` identifies the **possession update** season. `--data-dir` points to the CourtIndex cache root.

```bash
python train_bayesian.py --real --season 2025-26 \
  --model-dir models/phase3/real/RUN_ID \
  --data-dir data \
  --prior-history data/processed/prior-errors/prior-errors.parquet
```

For that example, collect and validate the following offline inputs before running the command.

1. A genuine Phase 3 pair trained and selected using labels available by the 2024–25 observation cutoff. The [Phase 3 guide](phase3_data_guide.md) explains how to pair dated predictors with subsequent descriptive RAPM. Default Phase 3 splitting needs at least four labeled observation seasons.
2. Full 2024–25 season-end statistics, game logs and schedule, with any available tracking and hustle totals. The real snapshot is rebuilt from these caches. Never include 2025–26 games in those predictors.
3. The 2025–26 schedule, player directory and verified possessions with complete game coverage. At least 30 games and 3,000 eligible rows are required. Those checks reject smoke runs and leave empirical reliability to a separate validation study.
4. Earlier genuinely out-of-sample forecasts and corresponding RAPM labels with estimated measurement error. Historical forecasts must come from rolling fits that could have been trained by their recorded cutoffs. A model fit on the same labels cannot supply these residuals.

### Historical uncertainty input

Use one row per player and target regular season. Save the history with `utils.save_dataset`, a `build_metadata` sidecar for `dataset="prior-errors"` and `is_synthetic=False` in the metadata. Keep the underlying forecast manifests, label estimation method and game coverage available for audit.

| Columns | Requirement |
|---|---|
| `player_id`, `season`, `target_season`, `season_type` | Positive integer ID, observation season, immediately following season and `Regular Season` |
| `dataset_provenance`, `is_synthetic` | `real` and Boolean false |
| `trained_through`, `observation_date` | Last label used for fitting or selection, then forecast cutoff |
| `target_start_date`, `target_end_date`, optional `label_available_date` | One disjoint window per target season. Availability defaults to target end. Record later publication explicitly. |
| `predicted_offensive_rapm`, `predicted_defensive_rapm` | Frozen out-of-sample point forecasts |
| `target_offensive_rapm`, `target_defensive_rapm` | Corresponding later RAPM estimates in the same reference system |
| `label_offensive_variance`, `label_defensive_variance` | Independently estimated, strictly positive error **variances** of those labels in squared RAPM units |

`estimate_prior_scales` requires at least 100 distinct players and two nonoverlapping target seasons by default. Every record must satisfy

```text
trained_through ≤ observation_date < target_start_date
target_start_date ≤ target_end_date ≤ label_available_date < first update date
```

For each role, subtract estimated label-error variance from squared forecast error, average across rows, then take the square root. The method rejects a nonpositive corrected mean. In real mode the provisional missing scale is the larger of 4 and twice the larger role scale.

This correction assumes unbiased label errors independent of the forecast errors for true impact. Shared possessions, biased shrinkage, missing low-exposure players or unreliable label variances can invalidate it. A schema check cannot prove independence. Estimate measurement error from defensible independent historical evidence and validate coverage on later unused seasons. Never substitute simulated residuals.

## Verify offline

```bash
python -m pytest -q
```

The repository's default pytest selection excludes live NBA calls. Use the [validation report](phase4_validation_report.md) to compare observed counts, point errors, interval checks and data limitations.
