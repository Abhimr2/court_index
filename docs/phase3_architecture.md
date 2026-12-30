# Phase 3 statistical model architecture

A training example describes one player at a regular-season cutoff. The outputs are estimates of offensive and defensive RAPM in the following regular season. The two pipelines can use different algorithms. Predicted total RAPM is their sum in points per 100 eligible possessions. No 40–99 rating or uncertainty estimate is produced here.

See the [data guide](phase3_data_guide.md) for the complete column list, the [walkthrough](phase3_walkthrough.md) for runnable examples and the [validation report](phase3_validation_report.md) for observed results.

## Components

| Module | Responsibility |
|---|---|
| `feature_sources.py` | Check Phase 1 observations and the following period's Phase 2 descriptive RAPM exports, including source hashes and game dates. |
| `feature_engineering.py` | Define the ordered 47-column predictor list. Compute league-relative values using the whole observation roster before joining future outcomes. |
| `feature_builder.py` | Produce separate real snapshots, real labeled panels and fictional development panels with explicit period boundaries. |
| `statistical_model.py` | Expose the original builders, fit helpers, split logic, validation search, selection, metrics and pipeline persistence. No training runs on import. |
| `train_statistical.py` | Coordinate an explicit training run, compare with baselines, save the two winners and record the evidence needed to audit them. |
| `statistical_explanations.py` | Provide family-specific global measures, validation permutation importance and optional SHAP summaries. |
| `statistical_inference.py` | Verify a saved pair, validate eligible observations and export the two predictions and their sum. |

## Training inputs

Run from the repository root with the virtual environment active. Select one data source explicitly.

| Command | Input relative to the data root |
|---|---|
| `python train_statistical.py --synthetic` | `processed/phase3-synthetic/phase3-synthetic.parquet` |
| `python train_statistical.py --real` | `processed/phase3-training/phase3-training.parquet` |

The data root defaults to `data/`. The matching JSON sidecar belongs under `metadata/`. Preparing a real training panel requires multiple historical feature seasons and verified RAPM labels for each following season. A single current snapshot has no outcomes to learn from. Real training must fail when the required table is missing. Synthetic rows and artifacts stay separate throughout training and inference.

The supervised schema is 47 predictors, two targets and nine metadata fields. The targets are `target_offensive_rapm` and `target_defensive_rapm`. Player IDs, date ranges, season identifiers and provenance travel with the rows and never enter the predictor matrix. Individual missing feature values are allowed. A missing predictor column, an infinite value, a missing or nonfinite target, or a duplicate player-season key blocks training.

## Chronological checks

Within each row, require

```text
observation_start_date <= observation_date < target_start_date <= target_end_date
```

Each observation season has one calendar window and one immediately following target season. Observation windows must be ordered and disjoint from one another. The same applies to target windows. A previous label window can coincide with the next season's **feature** window. The label is usable only once that window ends.

Across partition boundaries, require

```text
latest training label end <= earliest validation observation cutoff
latest validation label end <= earliest test observation cutoff
```

Cutoffs are inclusive at the end of a calendar day. Equality is valid under the data contract. If real outcomes become available later than their period end, use the actual publication date before making a historical availability claim. Later corrections cannot be reconstructed from a current aggregate cache.

| Default synthetic partition | Observation seasons | Rows | Last label date |
|---|---|---:|---|
| Training | 2016–17 through 2020–21 | 1,575 | 2022-04-15 |
| Validation | 2021–22 | 315 | 2023-04-15 |
| Test | 2022–23 and 2023–24 | 630 | 2025-04-15 |

`--validation-seasons` and `--test-seasons` reserve whole seasons from the end. Both counts must be positive. Every earlier season goes to training. The default one validation and two test seasons require at least four labeled observation seasons in total. A one-season validation block is sensitive to the choice of year. A larger validation block is still a single predefined holdout.

## Selection and evaluation

1. Each candidate is a pipeline. Ridge learns training medians and a standardization transform. A decision tree learns training medians. LightGBM consumes missing values directly. The two imputers keep entirely missing columns so positions remain stable. An empty source column contains no evidence from which to learn a relationship.
2. Evaluate the original grids with `GridSearchCV` and `PredefinedSplit`. Use validation MAE only. Compare negative MAE by maximizing the search score, then report its positive magnitude. The six searches cover three algorithms and two targets. A failed fit or nonfinite candidate score stops selection. Control outer concurrency with `--n-jobs`. Each LightGBM fit uses one worker to avoid nested parallelism.
3. Pick the family and hyperparameters for each target independently. The search refits its best configuration on combined training and validation rows. Use a separate training-only fit of the selected configuration for validation predictions. This keeps validation rows out of their own fit, although selection has used their outcomes.
4. Compute MAE, RMSE and R² for offense, defense and their row-wise sum. Compare with predictions set to the earlier sample's mean. The validation reference uses training rows. The test reference uses training plus validation rows. The two saved pipelines use that same development period. Changing test outcomes must leave selection and model parameters unchanged.
5. Compute family-specific global explanations on the refitted pipelines. For model-agnostic explanations use the selected training-only fits and validation observations. `--permutation-repeats` controls repeated shuffling. `--shap` enables an optional extra analysis. These diagnostics do not choose winners. Highly correlated features can share importance, and no explanation establishes causality.

## Persistence and inference

The default artifact layout is

```text
models/phase3/
  synthetic/<run-id>/
    metadata.json
    explanations.json
    offense_model.joblib
    defense_model.joblib
  real/<run-id>/
    ...
```

`--output-dir` selects the base directory. A run stores the full fitted pipelines, including learned transformations. Keep each pair with its own manifest. The manifest binds the model version, ordered feature and target definitions, algorithm and hyperparameters by side, training source and digest, data provenance, software versions, split boundaries, evaluation metrics and file checksums. `trained_through` is the latest label date used for the development fit. The saved pipelines never use the test labels for fitting.

Training first writes into a temporary directory. Before publishing, it reloads both pipelines and checks their validation predictions against the originals with relative and absolute tolerances of 1e−12. A successful run moves into its own UTC-stamped directory. The CLI reports that path as `model_dir`.

Use `load_bundle(model_dir, synthetic=True)` for a synthetic run. It checks the metadata and both model file hashes before loading, then checks each pipeline's type and feature order. Only deserialize trusted joblib files. Matching checksums detect accidental changes, but an attacker could replace a file and its manifest together. Earlier pairs saved only by `save_models` lack this manifest. Create a managed run for use with the inference interface.

`predict_priors(frame, model_dir, synthetic=True)` accepts a synthetic frame with the ordered feature set, `player_id`, `season`, `season_type`, `observation_date` and `is_synthetic`. It never requires outcomes. Omit the synthetic opt-in for genuine observations and a genuine run. The Python API rejects cutoffs earlier than `trained_through`. The CLI can read a full panel, report skipped early observations and export eligible rows with a sidecar. It fails if no rows qualify.

| Output | Contract |
|---|---|
| `player_id`, `season`, `season_type`, `observation_date`, `target_season` | Identify an observation and its next regular season. |
| `predicted_offensive_rapm`, `predicted_defensive_rapm` | Finite points added and points prevented per 100 eligible possessions. |
| `predicted_total_rapm` | Sum of the two predictions. |
| `model_version`, `dataset_provenance`, `is_synthetic`, `training_dataset_sha256` | Identify the implementation, data origin and exact training dataset. |

## Phase 4 boundary

The [Phase 4 pipeline](phase4_architecture.md) now reads the fitted pair through `predict_priors`. It requests the full observation roster and handles missing forecasts separately by role. The default Phase 3 CLI still requires finite forecasts.

The interface supplies candidate prior means only. Real-world calibration would require a sequence of historical forecasts. For each cutoff, fit using only labels available then, save the forecast and later compare it with the corresponding realized RAPM. Keep the residuals separated by target and consider differences in minutes, role, season and missing-data coverage. Use enough observations in each group and inspect both bias and dispersion. If estimating uncertainty for the sum, include the covariance between offensive and defensive residuals.

Observed RAPM contains measurement noise, particularly for players with limited possessions. Residual spread therefore includes both forecasting error and noise in the labels. A future calibration step must account for that distinction, avoid counting the same possessions twice and check interval coverage on later, unused seasons. Players who never receive reliable next-season ratings are also underrepresented. Synthetic errors, coefficient magnitudes and permutation variability cannot supply a defensible NBA prior variance. No Bayesian update or uncertainty value is implemented in Phase 3.
