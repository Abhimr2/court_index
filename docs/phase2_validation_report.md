# CourtIndex Phase 2 validation report

Reviewed on December 27, 2026 for the 2024-25 regular season.

**The offline implementation passed its tests. Full-season empirical validation remains open.** The real cache covers four of 1,230 indexed games. On the one held-out game, the training-average baseline had lower errors than RAPM. All 71 player ratings are flagged `insufficient_data`. The provisional 40–99 conversion has no empirical calibration.

## Offline regression suite

From the repository root, the independent QA run used the project's virtual environment.

```bash
.venv/bin/python -B -m pytest -p no:cacheprovider -q
```

**107 passed, 3 deselected in 3.30s.** The three deselected tests contact NBA services. Phase 1 also ran independently with 64 passing tests. The five Phase 2 files contributed 43 passing cases.

| Test file | What was checked |
|---|---|
| `test_matrix_builder.py` | Whole-possession exclusions, repeated observations, scoreless rows, invalid and unknown IDs, numeric strings, empty inputs, stable indexing, CSR dimensions and signs, rates and weights |
| `test_rapm.py` | Known effects of +7 offensive and +4 defensive points per 100, weighted fitting versus repeated rows, role centering, neutral unseen roles, counts, sample flags, invalid input and JSON consistency |
| `test_rating_engine.py` | Anchors, interpolation, half-up rounding, clamping, monotonicity, unchanged RAPM, quality flags and deterministic ties |
| `test_evaluation.py` | Whole-date splits, grid expansion, unseen players, hand-calculated baselines and team-game metrics. Changing only test outcomes left training coefficients, validation scores, penalty and stability unchanged. |
| `test_train.py` | Hashed Phase 1 caches, season and schedule checks, game-file precedence, score reconciliation, CLI help and fixed alpha, automatic smoke mode, named player exports and reconstruction of held-out RMSE from disk |

The integration suite used temporary synthetic data, including 30 games with 3,000 observations. A separate reproducibility check ran the CLI twice on 3,600 synthetic possessions across 30 dates with seed `20241227`. The split contained 18, 6 and 6 games. Both runs selected alpha 100 and produced identical ratings hashes, evaluation data and model payloads. Reloaded predictions matched fresh fits exactly. Of 21 synthetic players, 20 met the sample threshold and one appeared only in testing. These checks establish software behavior. They provide no evidence about NBA player quality.

## Cached NBA smoke test

```bash
.venv/bin/python train.py --season 2024-25
```

The run used local files only. The four games represent **0.33%** of the indexed season. The loader preferred individual game files and skipped 415 overlapping aggregate rows before filtering.

| Coverage measure | Count |
|---|---:|
| Source rows after resolving file overlap | 911 |
| Distinct recorded possessions | 796 |
| Rows excluded from 110 split possessions | 225 |
| Other rows marked invalid by Phase 1 | 14 |
| Eligible complete possessions | 672 |
| Eligible possessions with zero points | 332 |

The eligible fraction was 672 / 796, or **84.42% of recorded possessions**. The row-level audit also balances, with 672 kept and 239 excluded. Excluding entire split possessions prevents attributing the whole score to only the final lineup. This rule can change which game situations are represented, so eligibility should be checked again on the larger sample.

### Chronology and validation

| Split | Game date | Games | Eligible possessions | Players unseen in training | Unseen lineup slots |
|---|---|---:|---:|---:|---:|
| Train | 2024-10-22 | 2 | 314 | 0 / 40 | 0 / 3,140 |
| Validation | 2024-10-23 | 1 | 184 | 21 / 21 | 1,840 / 1,840 |
| Test | 2024-11-12 | 1 | 174 | 10 / 19 | 939 / 1,740 |

All validation and test possessions included at least one unseen player. Every validation player received zero centered impact, so each candidate predicted the training baseline of 122.611 points per 100. Alpha values 1, 10, 100, 1,000 and 10,000 all yielded validation RMSE 119.567. **Alpha 1,000 was the fallback** because validation could not distinguish the candidates.

### Held-out errors

The training-only model and both training-only benchmarks predicted 174 possessions. MAE and RMSE use points per 100 eligible possessions. The team-game rows compare two offensive rates, one per team. Each rate aggregates only that team's eligible possessions.

| Unit | Predictor | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Possession | RAPM | 115.570 | 120.898 | −0.0063 |
| Possession | Training average | 115.257 | 120.576 | −0.0009 |
| Possession | Unadjusted plus-minus | 116.823 | 122.085 | −0.0261 |
| Team-game | RAPM | 8.167 | 10.850 | −3.4001 |
| Team-game | Training average | 5.172 | 6.328 | −0.4969 |
| Team-game | Unadjusted plus-minus | 21.807 | 22.088 | −17.2352 |

All R² values are negative. For this sample, predicting the observed test mean would have had lower squared error. The observed test mean is a retrospective reference for R² and was never supplied to training or model selection. Two team-game outcomes are too few to judge comparative performance.

### Stability and artifacts

Adding validation games to the training fit changed the original 40 players' total RAPM by 0.0314 points per 100 on average in absolute value. Ratings moved by 0.10 on average and at most one point. **Zero training players gained any new exposure.** The comparison reflects changes in the reference level and joint fit. It cannot establish how ratings respond to more minutes for the same player.

After evaluation the descriptive fit used all 672 eligible rows, 142 columns and 6,720 nonzeros. Its intercept was 115.923 points per 100. The exported ratings use this refit. The model bundle keeps the training-only fit separately for reproducing test errors.

- `data/processed/player-ratings-smoke/2024_25/regular_season/player-ratings-smoke.csv`
- `data/metadata/player-ratings-smoke/2024_25/regular_season/player-ratings-smoke.metadata.json`
- `data/metadata/rapm-model-smoke/2024_25/regular_season/rapm-model-smoke.json`

Independent reload checks matched the CSV digest to the bundle and reproduced all three held-out possession metrics. The maximum difference between raw and centered descriptive predictions on the observed rows was approximately 2.84 × 10⁻¹⁴ points per 100.

## Remaining empirical work

No full-season collection was started. When ready to run the lengthy collection, reuse the validated per-game caches by omitting `--refresh`, then retrain.

```bash
.venv/bin/python main.py --season 2024-25 --dataset possessions
.venv/bin/python train.py --season 2024-25
```

Review missing and excluded games, lineup overlap, validation sensitivity to alpha, both held-out baselines and stability among players who gained exposure. A larger sample and a separate calibration study are needed before treating the rankings as reliable. The 500-possession minimum on each side is a reporting convention. It provides no confidence interval.
