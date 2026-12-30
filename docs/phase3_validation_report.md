# Phase 3 statistical model validation

December 28, 2026 · CourtIndex · `courtindex-statistical-v1`

**Implementation verified on fictional data. NBA predictive accuracy remains unknown.** All 18 original functions and all three search grids were retained. The new pipelines reproduced the original saved offense and defense predictions exactly on 630 synthetic test observations. The original files remained unchanged.

## Inputs and chronological checks

The run used `data/processed/phase3-synthetic/phase3-synthetic.parquet`, seed 42, SHA-256 `67adc02ad5d8de645c07767f4909f65c9a2d028323972101ac82809230b2ae01`. The 2,520 rows represent 620 fictional players at eight observation cutoffs. The 47 predictors contain 2,231 missing cells. Both targets are complete. The two outcomes simulate later impact and were never estimated from NBA possessions.

| Block | Observation seasons | Rows | First prediction cutoff | Final label available |
|---|---|---:|---|---|
| Train | 2016–17 through 2020–21 | 1,575 | 2017-04-15 | 2022-04-15 |
| Validation | 2021–22 | 315 | 2022-04-15 | 2023-04-15 |
| Test | 2022–23 through 2023–24 | 630 | 2023-04-15 | 2025-04-15 |

These dates use end-of-day availability. The last training label and the first validation cutoff fall on the same date. The same holds at the validation/test boundary. Each row's own outcome period starts strictly after its observation cutoff. The CLI excluded 1,890 earlier rows when generating forecasts with the final pair. It preserved 630 eligible player-seasons and wrote 12 columns, including identifiers, dates and provenance.

## Model selection

The six predefined searches used training data to fit candidate pipelines and validation mean absolute error (MAE) to choose settings. The three original grids contain 94 combinations per side, or 188 scored candidates in total. Smaller MAE wins separately for each outcome.

| Algorithm | Configurations per side | Offense validation MAE | Defense validation MAE |
|---|---:|---:|---:|
| Ridge | 6 | **1.017119** | **1.162778** |
| Decision tree | 16 | 1.206241 | 1.231242 |
| LightGBM | 72 | 1.078071 | 1.164849 |

Ridge won both sides at `alpha=0.01`, the smallest value in the original grid. The defense gap to LightGBM was only 0.002071 on a single validation season. This does not establish that ridge will consistently outperform LightGBM. The grid and model choices were left unchanged after examining the test results.

The training workflow reconstructs the selected settings on training rows alone and verifies that their validation MAE agrees with the grid scores. The two persisted pipelines come from the search refits on 1,890 development rows. The test block never participates in search, refitting or explanation.

## Validation metrics

Errors are in simulated points per 100 possessions. Combined errors compare the sum of the two predictions with the sum of the two labels on each row. The baseline uses the corresponding mean of the 1,575 training outcomes.

| Target | Predictor | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Offense | Ridge | 1.0171 | 1.2882 | 0.6609 |
| Offense | Mean | 1.8008 | 2.2489 | −0.0334 |
| Defense | Ridge | 1.1628 | 1.4655 | 0.4171 |
| Defense | Mean | 1.5256 | 1.9198 | −0.0003 |
| Combined | Sum of predictions | 1.5425 | 1.9390 | 0.5780 |
| Combined | Mean | 2.4215 | 3.0171 | −0.0217 |

## Held-out metrics

The test reference uses the mean of all training and validation outcomes. The earlier project had already inspected these fictional test periods. They remain excluded from this run's selection process, but they do not constitute a new independent experiment.

| Target | Predictor | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Offense | Ridge | 1.1089 | 1.3762 | 0.5901 |
| Offense | Mean | 1.7643 | 2.2048 | −0.0520 |
| Defense | Ridge | 1.1409 | 1.4701 | 0.4463 |
| Defense | Mean | 1.5531 | 1.9865 | −0.0109 |
| Combined | Sum of predictions | 1.6420 | 2.0240 | 0.5224 |
| Combined | Mean | 2.3701 | 3.0104 | −0.0565 |

A separate calculation reproduced all held-out metrics from the exported predictions and all six validation and test baseline comparisons from the earlier labels.

## Explanations and multicollinearity

The centered and scaled training design had numerical rank 41 across 47 columns. Points per 36 and per 100 correlated at 0.9950. For blocks the correlation was 0.9983. Total rebounds per 100 equaled the sum of offensive and defensive rebounds per 100 up to rounding. Distance per 36 and average speed had correlation 1.0 in the simulator.

The offensive ridge refit assigned standardized coefficients of approximately +2.613 to blocks per 36 and −2.463 to blocks per 100. These features usually move together. The two coefficients can offset one another in an ordinary observation. Neither coefficient establishes the effect of improving shot blocking on offense.

`explanations.json` stores coefficients, tree impurity reductions and LightGBM gain and split counts for the six fitted family/target pairs. Each selected training-only pipeline also received five validation permutations per feature. Shuffling one column can break natural relationships or leave a near-duplicate intact. A large or small change in MAE therefore cannot establish causal basketball importance. SHAP was absent in this environment. Its optional dependency error was tested. No SHAP values were computed.

## Verification and reproduction

```bash
source .venv/bin/activate
python -m pytest -q
python train_statistical.py --synthetic
```

The full offline run passed **161 tests** with three network tests deselected. This includes the 135 existing checks, 19 statistical model tests and seven statistical integration tests. Coverage includes import safety, missing columns and cells, whole-season boundaries, label timing, tuning and error paths, separate winners, independent test perturbation, mean baselines, combined errors, pipeline reloads, explanation dispatch, CLI execution, artifact integrity and synthetic/real separation.

One full run with one grid worker and a second isolated run with two workers produced identical validation search results, metrics and explanation checksums. Both reloaded prediction vectors matched exactly across runs. The permanent run used Python 3.14.6, scikit-learn 1.10.0, LightGBM 4.7.0 and joblib 1.6.0. See the manifest for the remaining dependencies.

The recorded local model directory is `models/phase3/synthetic/20261228T232957703788Z/`. It contains `metadata.json`, `explanations.json`, `offense_model.joblib` and `defense_model.joblib`. The corresponding export is `data/processed/statistical-priors-synthetic/statistical-priors-synthetic.parquet`. Reproduce the inference step with

```bash
python statistical_inference.py --synthetic \
  --model-dir models/phase3/synthetic/20261228T232957703788Z \
  --input data/processed/phase3-synthetic/phase3-synthetic.parquet \
  --output data/processed/statistical-priors-synthetic/statistical-priors-synthetic.parquet
```

New runs use their own identifiers. The local data and model directories are ignored by Git. For the complete interface and an example using fresh run paths, see the [walkthrough](phase3_walkthrough.md).

## What remains before NBA use

The genuine 2024–25 snapshot has 569 players and zero next-season labels. The only available Phase 2 outputs cover four games from that same season, all flagged as insufficient. The real training CLI correctly rejected the missing real labeled panel. No real training labels were fabricated.

For the default split, prepare at least four labeled observation seasons with verified following-season RAPM. Four consecutive observations therefore require coverage across at least five distinct seasons. The minimum allows one training season and does not guarantee enough evidence for a reliable model. More seasons, repeated prospective cutoffs, stable possession coverage, appropriate availability dates and analysis of selection bias among returning players are necessary.

The Phase 4 interface produces candidate means only. Use genuine future prediction errors and account for noisy RAPM labels before estimating prior uncertainty. The [architecture guide](phase3_architecture.md#phase-4-boundary) discusses calibration and covariance. No prior variance, Bayesian update or overall rating was produced.
