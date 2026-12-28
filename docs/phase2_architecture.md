# Phase 2 architecture

CourtIndex fits one offensive and one defensive effect per player using only the eligible possessions in a season and season type. Every effect is in points per 100 eligible possessions. The output describes on-court associations conditional on the other players in the model. It cannot isolate a player's causal contribution.

## Module boundaries

| Module | Responsibility | Output |
|---|---|---|
| `train.py` | Verify local inputs, coordinate evaluation and refit, join names, persist outputs | CLI summary, CSV, sidecar, model bundle |
| `matrix_builder.py` | Validate Phase 1 observations and map players to sparse columns | Eligible rows with exclusion counts, player index, CSR matrix, targets, weights |
| `rapm.py` | Check the design, fit and center weighted ridge, count exposures, serialize and restore | Fitted scikit-learn Ridge and per-player effects |
| `evaluation.py` | Split games, select a penalty, handle new players, compare models and measure changes | Training-only model, mapping and evaluation report |
| `rating_engine.py` | Convert total impact using versioned anchors, preserve quality flags and sort | Deterministically ordered ratings |

The [Phase 1 architecture](architecture.md) documents reconstruction. Training only reads local inputs. It uses `utils.py` for paths, metadata, validation and atomic file replacement. It does not initiate a collection.

## Input contract and provenance

1. Resolve `processed/possessions/<season>/<season_type>/` under `--data-dir`. Validate each selected file's sidecar, schema version, completeness, SHA-256 digest, dimensions, required columns and season scope. A file marked complete can cover a deliberately limited request.
2. Read sorted `possessions__<game_id>.parquet` files first. A complete `possessions.parquet` contributes only games missing from those files. Count ignored overlap separately. Skip an explicitly incomplete aggregate when individual games are available. A corrupt selected cache or contradictory game identity stops the run.
3. Check ten-digit game IDs, row-level season and season type and the per-game filename. If Phase 1 reports failed reconciliation with official totals yet marks rows valid, stop. Missing official totals produce a note when the per-game reconciliation flag is false. Aggregate-only input relies on Phase 1 row flags. If a cached game index is present, check eligible game dates and available home/away team pairs against it. Without an index, the season denominator is unknown.
4. Use the cached `raw/players/players.csv` directory when available, otherwise the offline static directory bundled with `nba_api`. Join `full_name` by numeric `player_id`. Directory membership verifies identity only. Current activity, box statistics and future scoring never enter the features.

The minimum training schema includes `season`, `season_type`, `game_id`, `game_date`, `observation_id`, `possession_id`, `observation_type`, `valid`, `points`, `possessions`, both team IDs and `off_player_1` through `off_player_5` plus `def_player_1` through `def_player_5`. A nonempty `invalid_reason` also disqualifies a row.

### Observation policy and changes to the original matrix builder

The original five function names, sorted ID order, two role blocks, signs, COO-to-CSR conversion, target formula and exposure weights remain. The three-row example now includes identifiers and runs only under `python matrix_builder.py`, so imports stay quiet.

- Check all source rows **before** taking the original valid, complete, one-possession subset. Reject all copies of a duplicated `(game_id, observation_id)`. Multiple rows with the same `(game_id, possession_id)` are ambiguous even when the final row is valid. A substitution may have changed who earned or conceded points. Discarding the earlier stint alone would give its credit to the closing lineup.
- Reject blank keys, flagged observations, invalid dates, equal or invalid team IDs, bad counts and negative, fractional or nonfinite points. Retain zero-point possessions. Require ten different, finite, positive integer IDs known to the directory. Normalize accepted numeric text before grouping and summing.
- `frame.attrs["exclusions"]` assigns one primary reason per rejected row in check order. Independent split counters count repeated possession keys and affected rows, which can overlap duplicate errors. The inclusion fraction uses distinct non-null game/possession keys as its denominator. An observation count and a possession count can differ. Lost substitution sequences can systematically change which situations the model sees.
- Vectorized lookup replaces Python row iteration. A malformed mapping, repeated player or unknown ID passed directly to the matrix builder raises an error. Prediction handles newcomers explicitly before calling it.

## Model contract

For `P` observations and `N` players, `X` has shape `P × 2N`. Each row stores exactly ten nonzero entries. Player `i` contributes `+1` at `i` on offense or `−1` at `N + i` on defense. Sparse storage grows with the number of occupied slots. Only the tiny standalone demonstration prints a dense matrix.

For row `j`, let `w[j]` be its positive possession count and `y[j] = 100 × points[j] / w[j]`. Phase 2 currently accepts one whole possession per row. The lower-level target, weight and ridge functions also support positive aggregate exposures.

```text
prediction = intercept + sum(offensive effects) − sum(defensive effects)
objective  = sum_j w[j] × (y[j] − prediction[j])² + alpha × sum_i coefficient[i]²
```

`Ridge` uses sparse LSQR with an unpenalized intercept, tolerance `1e-10` and at most 10,000 iterations. Positive finite alpha shrinks large effects, particularly for players who almost always appear together. Ridge cannot identify which of two inseparable teammates deserves the credit. Dimensions, signs, role overlap, finite values, positive weights and iteration limits are checked.

### Reference and sign

`X.T @ weights` counts offensive exposures in the first block and negative defensive exposures in the second. Negate the latter **counts** to obtain positive weights. The defensive coefficient already represents points prevented because its column is negative. Total RAPM adds the two player coefficients.

Let `mO` and `mD` be the raw offensive and defensive means, each weighted by that role's exposures. Subtract the corresponding mean from each observed role. Replace the intercept with `raw_intercept + 5 × (mO − mD)`. This cancels the shift of five players on each side, preserving every fitted prediction. Each centered role averages zero by exposure and the intercept is the fit's weighted scoring average. A role with zero exposure is neutral on a future lineup. Both raw and centered values are saved.

## Chronological evaluation

- Count games by date. Choose dates nearest 60% and 80% of cumulative games while reserving a whole date for each remaining split. A date stays together. Conflicting dates for a game fail, and fewer than three dates leave test metrics and the held-out model absent or null.
- Construct the training index using training rows alone. For another split, append new IDs in a temporary mapping. Pad each half of the coefficient vector with zeros so the defensive block moves with its offset. Never estimate a cold-start effect from that split. Report unseen IDs, slots and affected rows separately.
- Train one model per alpha in `1, 10, 100, 1000, 10000`. Minimize possession-weighted validation RMSE. An exact tie favors stronger regularization. A numerically flat grid uses 1,000 and records `uninformative_validation_default`. With at least ten training games and three validation games, an edge winner extends the search by one decade at a time, at most three times. The report flags a remaining boundary. `--alpha` bypasses selection. With fewer than three dates use the fixed value or 1,000 for the descriptive fit only.
- Score the selected **training-only** model on the test dates. The league-average predictor always uses the training weighted mean. For unadjusted plus-minus compute each player's on-court offensive rate minus their on-court rate allowed, substituting the training mean for a missing side. Predict the training mean plus half the difference between the two lineups' mean net ratings. Averaging limits repeated team credit. Halving converts the two-sided margin to a one-sided scoring estimate. Unseen players contribute zero net. This benchmark has no tuned parameters.
- Report MAE, RMSE and R² at possession level and for each `(game_id, offensive_team_id)` rate. Weight by exposure within each group, then give every team-game one vote. Rates cover only eligible possessions. R² uses held-out target variance, can be negative, and is null for constant targets.
- At the chosen alpha, compare training ratings with a refit on training plus validation. Report changes for training players and how many received new exposure. Even a player with no new minutes can move as the reference changes. This overlapping comparison cannot establish out-of-sample reliability.
- After freezing the report, train a separate **descriptive** model on all eligible rows. Only this fit supplies the ratings export. The test rows now contribute to descriptions and must never be used to assess this fit.

## Output and reproducibility

The CLI writes a ranked CSV with its Phase 1 metadata sidecar and a separate JSON model bundle. Paths appear in the [README](../README.md). Existing outputs for the same season, season type and mode are replaced individually. Generated data stays under Git-ignored directories by default.

The CSV contains `player_id`, `player_name`, `season`, `season_type`, `offensive_rapm`, `defensive_rapm`, `total_rapm`, `overall_rating`, `rank`, `offensive_possessions`, `defensive_possessions`, `total_possessions`, `sample_quality`, `model_version`, `rating_scale_version` and `run_mode`. The rating scale is provisional and uncalibrated.

| Total RAPM | −8 | −6 | −4 | −2 | 0 | +2 | +4 | +6 | +8 | +10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | 40 | 50 | 60 | 70 | 78 | 85 | 90 | 94 | 97 | 99 |

Interpolate between neighbors, round half up using decimal arithmetic and clamp at the endpoints. Rank descending by unrounded impact, with ascending player ID breaking exact ties. A player with fewer than 500 possessions on either side receives `insufficient_data`. Smoke mode applies this flag to everyone and separates the outputs. The thresholds in `train.py` and `rapm.py` are reporting conventions, never confidence intervals.

The JSON includes `evaluation.splits`, candidate scores, test metrics, stability, scope, coverage, input hashes, selected alpha, scale anchors, dependency versions, the ratings hash and both fits. Each fit has its own mapping, solver settings, exposure counts, raw parameters, role means and centered parameters. Use `model_from_dict` to restore and validate a fit, then `predict_rapm` with its matching index. The CLI checks a JSON round trip before exporting. See the [walkthrough](phase2_walkthrough.md) for runnable code and the [validation report](phase2_validation_report.md) for measured results.
