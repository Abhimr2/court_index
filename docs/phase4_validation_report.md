# Phase 4 validation report

**Implementation complete for offline development. Real NBA validation remains open.** The run below uses entirely fictional lineups, scoring and player effects. It checks the software and assumptions under one simulated process. The observed differences do not establish NBA predictive superiority, real player ratings or calibrated NBA uncertainty.

## Reproduce the recorded run

From the CourtIndex root on December 29, 2026, the command was

```bash
.venv/bin/python -B train_bayesian.py --synthetic \
  --model-dir models/phase3/synthetic/20261228T232957703788Z \
  --season 2024-25 --seed 42
```

The run produced `models/phase4/synthetic/20261229T211618011698Z/`. Generated files are excluded from Git. The [walkthrough](phase4_walkthrough.md) describes regeneration on a fresh checkout and the verified loader. A rerun creates a new timestamped directory.

| File | Verified content |
|---|---|
| `ratings.parquet` | 35 fictional players × 27 columns. 34 players had both prior means and one had neither. 34 met the Phase 2 exposure standard, one fell short. |
| `ratings.metadata.json` | CourtIndex sidecar with hash, season, row count, model version, cutoff and synthetic flag |
| `posterior.npz` | 35 ordered IDs, 70 coefficients, 70 × 70 covariance in raw and centered coordinates, intercepts, exposure, prior means and relative variances |
| `metadata.json` | Configuration, Phase 3 training and manifest hashes, source seeds, chronological windows, searches, evaluation, dependencies, file hashes and provenance |

The model version is `courtindex-bayesian-rapm-v1`. The run used Python 3.14.6, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0 and PyArrow 27.0.0. Both seeds were 42. The manifest records the other dependency versions.

## Chronology and evidence

The Phase 3 pair used training and selection labels through April 15, 2023. It predicted from all 360 fictional players observed on April 15, 2024. Reconstructing this snapshot avoids choosing prior recipients by next-season label availability. The simulator uses earlier statistical signals and independent random variation. It never uses the model's forecasts to generate scores.

| Period | Inclusive dates in 2024 | Games | Possessions | Players appearing |
|---|---|---:|---:|---:|
| Training | Oct 20 – Nov 6 | 36 | 7,200 | 34 |
| Validation | Nov 7 – Nov 12 | 12 | 2,400 | 35 |
| Development refit | Oct 20 – Nov 12 | 48 | 9,600 | 35 |
| Held-out test | Nov 13 – Nov 18 | 12 | 2,400 | 36 |

Development is the union of training and validation. All 12,000 simulated rows passed the Phase 2 eligibility checks. A validation debut appeared on 666 rows. The one test debut appeared on 661 rows and has no saved fitted slot. The validation debut had a pre-period forecast. The test debut used the fallback. Neither player's future outcomes influenced the earlier fit.

The stored posterior is the varying-prior model through **November 12, 2024**. This model was specified for the handoff before scoring the test period. No test possessions enter its posterior or noise estimate. No post-test refit was performed.

## Point prediction

Each regression searched α in `[1, 10, 100, 1000, 10000, 100000]` independently. Each selected 10,000 by minimum weighted validation RMSE. The development scoring mean was 107.9479 points per 100 possessions. All methods used identical test rows and possession weights.

| Model | Selected α | Validation RMSE | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|
| League scoring mean | — | — | 62.9899 | 81.9705 |
| Traditional RAPM | 10,000 | 85.9408 | 62.8673 | 81.8797 |
| Bayesian RAPM, uniform uncertainty | 10,000 | 86.0051 | 62.7931 | 81.8486 |
| Bayesian RAPM, varying uncertainty | 10,000 | 86.0111 | 62.7349 | 81.7878 |

These errors are **single-possession scoring errors expressed per 100 possessions**. One more point on one possession changes its target by 100. These numbers cannot be compared directly with player-level RAPM forecast errors or game-average scoring errors. The validation and test rankings differ, and the synthetic test RMSE gap between the baseline and varying model is only 0.1828.

## Uncertainty checks

The varying model used provisional standard-deviation inputs of 1.5 on offense, 2 on defense and 4 for missing forecasts. Validation squared errors, normalized by unit predictive variance, yielded an observation variance of 7,383.9326 in squared points-per-100 units for a single possession. The effective Gaussian prior covariance was **0.738393 × D**, where D contains the squared input scales. The [architecture](phase4_architecture.md) derives the intercept and coefficient terms.

| Nominal 95% interval | Coverage | Mean full width |
|---|---:|---:|
| Validation possession, development diagnostic | 94.38% | 337.1571 |
| Test possession | 95.92% | 337.1951 |
| Simulated latent offense | 34 / 35 | 4.6673 |
| Simulated latent defense | 34 / 35 | 5.8406 |
| Simulated latent total | 35 / 35 | 7.4451 |

Predictive intervals include new scoring noise and free-intercept uncertainty. Player intervals concern latent effects centered with the fitted exposure weights. Validation is reused for penalty and noise estimation. The latent comparison uses known simulated truth and only 35 players. These diagnostics cannot establish real-world calibration. Neither the synthetic truth nor test coverage was used to rescale the posterior.

## Automated and numerical checks

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short
.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_bayesian*.py tests/test_phase4.py
```

The complete offline run passed **259 tests**, with **3 live tests deselected**, in 13.50 seconds. The focused Phase 4 run passed **98 tests** in 4.13 seconds. Those 98 are included in the 259.

| File | Passed | Coverage |
|---|---:|---|
| `tests/test_phase4.py` | 47 | Prior order, fallback, regression equivalence, weighted reference solve, covariance, invalid inputs, intervals, model comparison and cutoffs |
| `tests/test_bayesian_calibration.py` | 22 | Intercept uncertainty, batching, observation weights, label noise, chronology and calibration |
| `tests/test_bayesian_ratings.py` | 15 | Centering, prediction invariance, covariance transformation, zero exposure, rating scale and provenance |
| `tests/test_bayesian_integration.py` | 14 | Full CLI, import safety, missing forecasts, debutants, holdout isolation, real-mode gates, corruption and reload |
| Existing Phases 1–3 | 161 | Existing offline suite |

Additional checks on the saved run reproduced both varying-model test metrics after reloading. Across all 9,600 development rows, the largest scoring change from centering was 1.42 × 10⁻¹⁴. Both exposure-weighted role means were within 1.1 × 10⁻¹⁶ of zero. The smallest centered covariance eigenvalue was approximately −2.16 × 10⁻¹⁵, consistent with floating-point roundoff in the two constrained directions. The two walkthrough Python examples ran successfully.

Changing every test score to zero in a regression test changed evaluation results while preserving the searches, noise, player table and all posterior arrays. Real mode exited with status 1 for both the synthetic bundle and the absent real bundle. No real artifact was produced. The four synthetic files passed the Git exclusion check.

## Evidence still required

The 2024–25 real snapshot contains 569 players and 53 columns, reconciled to 26,306 player-game rows through April 13, 2025. The real labeled Phase 3 panel and genuine model pair are missing. The possession cache covers **4 of 1,230 games** in 2024–25. Of 911 candidate rows, Phase 2 excludes 225 rows from split possessions and 14 invalid rows, leaving 672 eligible observations for 71 players. The existing smoke ratings cannot supply reliable labels.

For a real 2025–26 update, the outstanding requirements are

1. A historical panel pairing complete, dated regular-season predictors with the immediately following season's independently fitted, sufficient-exposure descriptive Phase 2 RAPM. The default Phase 3 split needs four or more labeled observation seasons. Fit and choose the Phase 3 models using only labels available by the earlier snapshot.
2. Frozen forecasts spanning at least two disjoint earlier target seasons and 100 distinct players, with label availability before the first update possession and defensible independent label-error variances for each role. The [historical input schema](phase4_walkthrough.md#historical-uncertainty-input) describes the required fields. These are minimum software checks. They cannot certify representativeness, forecast independence or unbiased label errors.
3. The matching earlier snapshot and full 2025–26 schedule, player directory and reconciled possession caches. The real CLI requires every indexed game represented, at least 30 games and 3,000 eligible possessions. An incomplete upstream schedule can still misstate season coverage. Audit it independently.
4. Additional untouched dates or seasons for player uncertainty and predictive validation, including role changes, rookies, low-exposure players and roster turnover. Historical RAPM shrinkage, selection into the labeled population, dependence between possessions and Gaussian approximations all need investigation.

No historical collection was launched. **Phase 5 development can consume the documented static snapshot in a fictional environment.** NBA deployment and empirical calibration remain open. No dynamic state update, transition law or process variance was implemented.

## Implementation and review

| Responsibility | Work completed |
|---|---|
| Architecture and integration | The lead connected Phase 1–3 inputs, chronological folds, the CLI and persistence. The independent review checked raw-coordinate debut offsets, compared them with an augmented regression, and identified provenance and date checks to enforce at the Python boundary. |
| Bayesian mathematics | Preserved the nine original functions, checked the weighted joint system, added input validation, aligned LSQR with Phase 2 and moved the demonstrations into a guarded `main()`. |
| Calibration and evaluation | Implemented prediction variance with a free intercept, development noise estimation, label-error correction and separate interval checks. The lead wired these into the three validation searches and common test period. |
| Rating engine | Applied the same exposure transformation to both posterior means and covariance, adjusted the intercept and reused the unchanged 40–99 mapping and exposure flag. |
| Testing | Added independent mathematical reference tests. The rating and calibration contributors tested their respective interfaces. The lead added CLI, leakage, persistence and isolation checks and ran all offline tests. |
| Documentation and artifacts | The documentation contributor wrote and tested the architecture and walkthrough examples. The lead published the verified bundle, checked the examples again, updated the project guides and recorded these results. |

**Created** `bayesian_inputs.py`, `bayesian_evaluation.py`, `bayesian_calibration.py`, `bayesian_ratings.py`, `bayesian_artifacts.py`, `train_bayesian.py`, the four test modules listed above and `docs/phase4_architecture.md`, `docs/phase4_walkthrough.md` and `docs/phase4_validation_report.md`.

**Updated** the existing `bayesian_rapm.py`, `statistical_inference.py`, `.gitignore`, `README.md`, `docs/phase3_architecture.md` and `docs/phase3_walkthrough.md`. The Phase 3 inference change is opt-in. Regular Phase 3 calls retain their original finite-output requirement. No Phase 1 or Phase 2 implementation, fitted Phase 3 bundle or dependency pin was changed by this work.
