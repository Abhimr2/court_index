# Phase 3 walkthrough

CourtIndex uses a player's completed season to estimate two outcomes for the next regular season. Offensive RAPM measures points added per 100 possessions. Positive defensive RAPM measures points prevented per 100. Add the predictions to get predicted total impact.

**Use synthetic mode for this walkthrough.** The development panel has 2,520 fictional player-seasons and 47 predictors. The 569 real NBA feature rows lack the following season's labels. No synthetic result measures NBA predictive accuracy.

## Run the project

From the repository root, activate the environment and run the training entry point.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_statistical.py --synthetic
```

If the development table is absent, first run `python feature_builder.py --synthetic --seed 42`. The [data guide](phase3_data_guide.md) describes every predictor. Importing `statistical_model` no longer reads the Parquet file, launches a search or writes models. The guard in `train_statistical.py` starts those steps only when you run the command.

## 1. Follow one row

A fictional player's 2021–22 row uses the season ending April 15, 2022. Its two outcomes cover October 20, 2022 through April 15, 2023. You know the features at the first cutoff. You cannot use that row's answers to fit a model until the second cutoff.

```python
from pathlib import Path
from utils import load_cached_dataset
from statistical_model import construct_features, construct_targets, split_dataset

path = Path("data/processed/phase3-synthetic/phase3-synthetic.parquet")
panel = load_cached_dataset(path)
if panel is None:
    raise ValueError("Rebuild the synthetic table and its metadata sidecar.")

train, validation, test = split_dataset(panel)
X = construct_features(train)
offense, defense = construct_targets(train)
print(X.shape, offense.shape, defense.shape)
print(validation[["season", "observation_date", "target_end_date"]].drop_duplicates())
```

`construct_features` selects only the names in `FEATURE_COLUMNS` in the saved order and converts the result to floating point. Using every numeric column would leak the answers and include player IDs. `construct_targets` returns offense first and defense second. The example gives a training matrix of shape `(1575, 47)` and two vectors of length 1,575.

`split_dataset` keeps entire seasons together. The default synthetic split is five observation seasons for training, one for validation and two for testing. A player can reappear in a later season. That matches the task of forecasting a returning player's next year. The important boundary is when the labels became available. See [chronological checks](phase3_architecture.md#chronological-checks) for the exact rules.

## 2. Separate construction from fitting

Each builder returns a fresh scikit-learn `Pipeline`. Each matching trainer constructs two independent pipelines, fits one per target, and returns the fitted pair. The trainers are useful for learning and controlled experiments. The main search uses the builders directly so it can try different settings.

| Builder and trainer | What to follow in the code |
|---|---|
| `build_ridge_model` and `train_ridge_models` | Replace missing values with training medians, standardize the columns, then fit a linear model. A larger `alpha` increases the penalty on large coefficients. |
| `build_tree_model` and `train_tree_models` | Impute missing values and learn threshold rules. `max_depth` limits successive decisions and `min_samples_leaf` controls how many examples must support a leaf. |
| `build_lgbm_model` and `train_lgbm_models` | LightGBM handles missing values directly. Each new tree helps correct the ensemble's remaining errors. Learning rate, tree count, depth, leaves and minimum child size control the fit. |

An imputer learns a median. A scaler learns a mean and a scale. They therefore belong inside the pipeline that the search fits on each training subset. Calculating them on the full panel would let future seasons affect earlier predictions.

## 3. Understand the search

`tune_model` combines training and validation rows so `GridSearchCV` can address them by position. `PredefinedSplit` assigns −1 to training rows and 0 to the one validation block. During scoring, each candidate learns from the −1 rows and predicts the 0 rows. Test rows never enter this search.

A key such as `regressor__alpha` means “set `alpha` on the pipeline step named `regressor`.” The original grids contain 6 ridge, 16 tree and 72 LightGBM settings per target. `tune_all_models` runs all three families for each of two targets. Each result is a fitted search keyed by `(family, side)`.

`select_best_models` chooses the best family separately for offense and defense. Scikit-learn maximizes the score. With `neg_mean_absolute_error`, −1.1 beats −1.4, so `-search.best_score_` is the positive validation MAE. A failed candidate or nonfinite score needs investigation before trusting the comparison.

**Why fit twice?** After comparing settings, `refit=True` fits the best configuration for each search on training plus validation. Its `best_estimator_` has already seen the validation targets. For validation predictions and explanations the trainer reconstructs the winning settings and fits only the training rows. The train-plus-validation winners supply test predictions and the saved pipelines.

## 4. Read the errors

- `evaluate_model` reports mean absolute error (MAE), root mean squared error (RMSE) and R². MAE gives the mean size of a miss. RMSE gives large misses more weight. A negative R² means squared errors exceed those from the evaluated sample's own mean. R² is undefined with a single observation or constant outcomes.
- `evaluate_baseline` predicts a constant learned from earlier labels. It uses training for validation and training plus validation for testing. This is a forecast you could actually have made at the cutoff.
- `evaluate_best_models` runs the two winners and reports offense, defense and combined errors. For the combined metric, add the two predictions for each player and compare with that player's sum of targets. An offensive overprediction of 1 and defensive underprediction of 1 cancel in total. Adding two MAEs would miss this.

Validation selects the settings, so validation accuracy is optimistic. Inspect the [validation report](phase3_validation_report.md) for the recorded outcomes. Reusing the same test seasons to revise the model would turn them into another validation set.

## 5. Explain a fitted model

`get_ridge_coefficients` pairs the fitted coefficients with the transformed feature names. For a varying standardized predictor, a one-standard-deviation increase changes the fitted prediction by its coefficient while the other transformed values are held fixed. The absolute value provides a ranking. The sign and magnitude describe the fitted relationship and cannot establish a causal basketball effect.

**Multicollinearity is visible in the data.** On the first 1,575 training rows in the seed-42 panel, Pearson correlations between per-36 and per-100 versions were about 0.995 for points, 0.997 for assists and 0.998 for blocks. Total rebounds per 100 equal offensive plus defensive rebounds per 100 up to floating-point rounding. A player cannot actually increase total rebounds while holding both components fixed. Ridge can distribute a shared signal across those columns. Individual signs or rankings can shift even if predictions change little.

`explain_model` dispatches by fitted regressor. `get_tree_importances` reports normalized reductions in training impurity. `get_lgbm_importances` reports split counts, total gain and gain share. These scores have different units from ridge coefficients.

`permutation_importance_table` shuffles one validation column at a time and measures the mean increase in MAE. A small value can mean a correlated feature supplies similar information. A negative value means the shuffled predictions happened to improve. The reported spread describes the repeated shuffles. It does not measure player uncertainty.

Open the run's `explanations.json` to see the results. `development_refits` contains a ranked list for each of the six family/target combinations. In `training_only_on_validation`, each side has a `permutation` list for its selected pipeline.

For optional SHAP summaries, install `shap` in a compatible environment and pass `--shap` to training. `shap_summary` uses up to 20 seeded validation observations as both background and sample. It reports mean absolute contributions, so treat the result as an approximate description of that sample. SHAP is optional for training and inference.

## 6. Reload and predict

`save_models` persists the two complete winning pipelines. `load_models` returns them in offense, defense order. For a managed run, use `load_bundle` so the metadata, feature order and checksums are checked too. Use only trusted local joblib files. Copy the exact run directory printed by training into the following command.

```bash
export MODEL_DIR="models/phase3/synthetic/REPLACE_WITH_RUN_ID"
python statistical_inference.py --synthetic \
  --model-dir "$MODEL_DIR" \
  --input data/processed/phase3-synthetic/phase3-synthetic.parquet \
  --output data/processed/statistical-priors-synthetic/statistical-priors-synthetic.parquet
```

The command reports how many rows were too early for the fitted model. For the default split, 630 rows have eligible observation cutoffs. The Python interface requires you to select eligible observations explicitly. Continue the earlier Python example in a session started with `MODEL_DIR` set.

```python
import os
from feature_builder import TARGET_COLUMNS
from statistical_inference import load_bundle, predict_priors

run = os.environ["MODEL_DIR"]
offensive_model, defensive_model, metadata = load_bundle(run, synthetic=True)
observations = test.drop(columns=list(TARGET_COLUMNS))
predictions = predict_priors(observations, run, synthetic=True)
print(metadata["trained_through"])
print(metadata["metrics"]["test"]["selected"]["combined"])
print(predictions.head())
```

This interface returns point estimates and provenance. The [Phase 4 walkthrough](phase4_walkthrough.md) shows how to update those estimates with later possessions and what historical errors are required to estimate real prior uncertainty.

## Patterns to reproduce in another project or interview

1. **Start with a row and a clock.** Describe the entity, prediction cutoff, outcome window and earliest moment each label becomes usable. Give an example of an invalid split.
2. **Write the feature contract.** Select columns explicitly. Test that changing an ID or future answer leaves the predictor matrix unchanged.
3. **Build fresh pipelines.** Explain what each transformation learns and why fitting it before the split leaks information.
4. **Separate search, selection and refitting.** Reproduce a predefined fold, explain a negative loss scorer and state which rows each fitted object has seen.
5. **Choose a benchmark you could have computed at the time.** Calculate a small combined-error example by hand before trusting library metrics.
6. **Test the deployed path.** Reload the pipeline and predict the same rows. Check prediction agreement, reject the wrong data source and ensure an import performs no training.
