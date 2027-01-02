# Phase 5 validation report

**The dynamic pipeline is ready for offline Phase 6 development with fictional inputs.** Genuine NBA accuracy, interval calibration, aging and inactivity effects remain unverified. Static traditional RAPM had the lowest test MAE and RMSE in this simulation. The six RMSEs were separated by less than 0.08 points per 100 possessions.

## Recorded run

The December 30, 2026 verification used the saved synthetic Phase 4 bundle at `models/phase4/synthetic/20261229T211618011698Z/`. The [walkthrough](phase5_walkthrough.md) covers the commands, custom grids, historical reads, forecast example and checkpoint format. The [architecture](phase5_architecture.md) explains the state, equations and evaluation design.

```bash
source .venv/bin/activate
P4=models/phase4/synthetic/20261229T211618011698Z
python train_dynamic.py --synthetic --phase4-dir "$P4" --seed 43 --stop-after 2
PARTIAL=models/phase5/synthetic/20261230T215308652557Z
python train_dynamic.py --synthetic --phase4-dir "$P4" --resume "$PARTIAL"
```

The example uses the recorded partial directory. For a new run, substitute the first command's printed `checkpoint_dir`. A fresh training invocation creates new directories. The verified final checkpoint is `models/phase5/synthetic/20261230T215309983521Z/`.

| Stage | Inclusive observation dates | Possessions | Player population |
|---|---|---:|---:|
| Phase 4 initialization | 2024-10-20 through 2024-11-12 | 9,600 | 35 |
| Development | 2024-11-13 through 2024-11-18 | 2,400 | 36 |
| Validation | 2024-11-27 through 2025-01-11 | 2,400 | 36 |
| Held-out testing | 2025-01-20 through 2025-03-06 | 2,400 | 37 |

The historical Phase 4 test dates serve as development evidence for this new experiment. Twelve fresh simulated dates supply validation and testing. Each contains two games with 200 complete possessions per game. The simulator changes latent offensive and defensive ability, benches one player across ten continuation dates and introduces a test-only player. Both teams' players can affect each scoring prediction.

The starting posterior already incorporates the first 9,600 observations. Replaying them verifies identity and reconstructs exposure, last appearances and the ledger. The filter receives only the next 7,200. The static comparisons independently refit on 14,400 observations through validation using their original Phase 4 penalties. The Bayesian refit starts with the original statistical prior.

## Tuning and held-out performance

The original three-row demonstration still evaluates 64 configurations. Its minimum MAE was 1.8569170423 and RMSE was 1.8631918751. Only offense is observed there. Defensive process variance zero wins a tie and provides no evidence of how NBA defensive ability changes.

The integrated search uses a separate **72-configuration** grid with noise on the possession-scoring scale. It varies both daily process variances, observation variance and both adjustment strengths. Each dynamic variant selects its own minimum weighted validation RMSE. No test score enters selection. All four winners chose offensive process variance 0.02, defensive process variance 0 and observation variance 5,907.1461. Enabled adjustments selected strength 1. These boundary choices are provisional.

| Method | Validation RMSE at selected settings | Test MAE | Test RMSE | Test 95% predictive coverage |
|---|---:|---:|---:|---:|
| Static traditional RAPM | — | **65.0277** | **84.4079** | — |
| Static Bayesian RAPM | — | 65.0856 | 84.4836 | — |
| Dynamic without adjustments | 83.4702 | 65.4248 | 84.4671 | 94.71% |
| Dynamic with aging | 83.4687 | 65.4532 | 84.4704 | 94.71% |
| Dynamic with inactivity | 83.4700 | 65.4256 | 84.4670 | 94.71% |
| Full dynamic | 83.4685 | 65.4538 | 84.4702 | 94.71% |

The full model was designated for the saved trajectory before test comparison. It had the best validation RMSE among the dynamic models. The test ranking leaves this choice unchanged. To explore new settings prompted by these results, reserve a later period for the next independent evaluation.

Every method scores the same 2,400 test possessions. The dynamic methods observe earlier test dates only after predicting them. The static models stay frozen. MAE and RMSE use single-possession outcomes expressed per 100 possessions. A one-point change in a single score changes its target by 100. These errors cannot be compared directly to player-level RAPM prediction errors.

The full model's mean 95% predictive interval width was 301.80 in those units. All four dynamic methods covered 2,273 of 2,400 outcomes. Discrete scores, wide Gaussian intervals and repeated lineups limit the informativeness of this statistic. The filter treats the raw scoring intercept as fixed. It preserves the full coefficient covariance but does not propagate separate intercept uncertainty. Static models supply point comparisons only. Player credible bounds summarize posterior uncertainty in total impact. Real-world coverage of those bounds remains unknown.

## Verification results

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider --tb=short
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_dynamic*.py tests/test_phase5.py --tb=short
```

The complete offline suite passed **409 tests** in 18.58 seconds. Three opt-in live tests were deselected. The focused Phase 5 suite passed **150 tests** in 6.73 seconds. Those 150 tests are included in the 409.

| Suite | Passed | Main checks |
|---|---:|---|
| Phases 1–4 | 259 | Existing offline behavior |
| `tests/test_dynamic_math.py` | 50 | Initialization, copies, singular covariance, weighted updates, dense, CSR and CSC equivalence, block sizes and invalid inputs |
| `tests/test_dynamic_adjustments.py` | 29 | Birthdays, leap years, age boundaries, absence spans, disabled adjustments and fallbacks |
| `tests/test_dynamic_artifacts.py` | 17 | Centering, rating scale, atomic storage, provenance and corruption |
| `tests/test_dynamic_evaluation.py` | 12 | Static reference fits, player order, ablations, validation selection and grid rejection |
| `tests/test_phase5.py` | 34 | Original example, entrants, prediction timing, score weighting, duplicate rejection and chronology |
| `tests/test_dynamic_integration.py` | 8 | Phase 4 handoff, full CLI, cutoff integrity, resume, forecast dates, import safety and real-mode safeguards |

The cross-agent review also verified the following properties.

- The first Phase 5 snapshot reproduced the Phase 4 offensive, defensive and total means, all three standard deviations and every overall rating exactly.
- A changed final test date left all model choices, validation scores, earlier errors and earlier rating snapshots unchanged.
- The January 29 partial checkpoint had 15,200 processed IDs. Its March 6 continuation matched a clean uninterrupted run exactly for every state field, the complete historical table and the experiment metadata.
- The final state has 74 coefficients and a symmetric 74 × 74 covariance matrix. Its smallest eigenvalue was 0.4804467. The historical table has 689 rows and 27 columns across 19 dates. Of the 37 final players, 36 met the Phase 2 exposure standard.
- The checked forecast example projected to March 13 while retaining March 6 as its evidence cutoff. Both documented Python examples ran successfully.
- Real mode exited with status 1 on both a synthetic Phase 4 bundle and an absent real bundle. The two synthetic checkpoints' eight files are excluded from Git.

## Performance and accuracy

```bash
python benchmark_dynamic.py --players 100 --rows 1200 --block-size 64 --repeats 5
python benchmark_dynamic.py --players 250 --rows 2400 --block-size 64 --repeats 5
```

The benchmark uses deterministic weighted five-on-five observations, seed 42, single-thread BLAS requested and a dense Joseph reference. Each timing is the median of five updates on this machine. A separate run measures peak traced allocations during one update with Python's `tracemalloc`. This excludes preallocated inputs and native BLAS workspace. It does not measure total process memory.

| Players / rows | Dense median | Bounded median | Speedup | Dense peak | Bounded peak | Peak ratio |
|---|---:|---:|---:|---:|---:|---:|
| 100 / 1,200 | 14.78 ms | 5.16 ms | 2.87× | 28.39 MiB | 1.47 MiB | 19.32× |
| 250 / 2,400 | 109.82 ms | 43.57 ms | 2.52× | 121.10 MiB | 8.18 MiB | 14.80× |

Across these runs, maximum absolute mean and covariance differences from the dense reference were 4.00 × 10⁻¹⁵ and 6.22 × 10⁻¹⁵. The update keeps cross-player covariance, processes at most 64 observation rows per solve and uses all rows. The quadratic player-state storage and potentially cubic checkpoint verification remain. Full-season throughput has yet to be measured.

## Implementation and ownership

| Agent or contributor | Work and files |
|---|---|
| Architecture and integration | The lead created `dynamic_inputs.py` and `train_dynamic.py`. The architecture reviewer checked Phase 4 reproduction, dates, roster order, prior evidence and provenance. |
| Mathematical validation | Preserved the state interfaces in `dynamic_model.py`, introduced exact bounded Joseph updates and added `benchmark_dynamic.py` and focused numerical tests. |
| Aging and inactivity | Added `dynamic_adjustments.py`, preserving the four helper names through imports in `dynamic_model.py`. Integrated elapsed-time effects and verified all bands. |
| Evaluation | Added `dynamic_evaluation.py`. The lead integrated the shared pre-update walk, search and history path in `dynamic_model.py`. |
| Ratings and artifacts | Added `dynamic_artifacts.py` with reporting projections, full-state storage, checksums and verified reloads. |
| Testing | The testing contributor exercised public workflow behavior. Specialist suites and lead integration tests cover the six new test files listed above. |
| Documentation | Added `docs/phase5_architecture.md`, `docs/phase5_walkthrough.md` and this report. Updated `README.md`, `docs/phase4_architecture.md` and `docs/phase4_walkthrough.md`. |

The lead preserved the user's uncommitted starting implementation, combined the modules, checked the saved outputs and ran the full suite. `.gitignore` excludes Phase 5 runs. `requirements.txt` now records the already installed `threadpoolctl` version used directly by the runner and benchmark. No earlier-phase model or rating mapping was modified.

## Real-data requirements and limits

The local 2024–25 cache contains 569 real player feature rows and 672 eligible possessions across 4 of 1,230 indexed games. The labeled Phase 3 training panel, historical prior-error dataset, real Phase 4 posterior and dated birth cache are absent.

A real run requires the following evidence.

1. Reconciled historical statistics, dated game logs and sufficient-exposure next-season descriptive RAPM labels for genuine Phase 3 fitting. Default Phase 3 splitting needs at least four labeled observation seasons. A historical forecast must use only labels known at its cutoff.
2. Real out-of-sample forecasts and reliable independent label-error variances. The current Phase 4 calibration gate requires at least 100 distinct players over two disjoint earlier target seasons. These thresholds alone cannot establish calibration.
3. A real Phase 4 posterior, its matching schedule, possession hashes and player-directory source, plus at least three distinct eligible game dates after the posterior cutoff in the same season. Three dates merely permit the software split.
4. Accurate birth dates available at the initial cutoff and appearance histories that distinguish genuine absences from incomplete feeds. Missing birth dates give neutral age drift. A run with no birth records cannot identify aging effects. Inactivity increases variance alone.
5. Several representative seasons spanning age groups, roles, turnover, injuries, returns and long gaps. Estimate strengths on chronological development and validation periods. Reserve additional untouched dates for interval coverage and generalization. A single season and six simulated test dates cannot support those conclusions.

The current model assumes independent Gaussian scoring errors with a constant raw intercept, diagonal process innovations and provisional age and absence bands. Updates are conditional on known lineups. Whole-day batches protect the forecast cutoff. The CLI saves the full dynamic trajectory and final covariance. Earlier joint covariances require an earlier checkpoint or a replay. The static models and reduced dynamic variants are comparison runs.

Phase 6 can read the documented checkpoint contract and test-record aggregates for development. For genuinely independent performance claims it will need fresh historical periods. Phase 7 readers will need to preserve source, date, player identity and synthetic status. Neither later phase was implemented. No historical collection was started.
