# Phase 6.8 historical NBA validation

**December 31, 2026 · Regular season · Real NBA data · Seed 42**

The validation procedure selected **Full Court Index**. On 223,521 eligible possessions in the following season, it reduced RMSE by **0.0775%** versus the previous season's mean. The effect is measurable and small. The separate next-season player model reduced combined RAPM MAE by **6.96%** on 380 returning players. The Gaussian intervals for scoring are poorly calibrated, and the player intervals are wide. Treat the leaderboard as an experimental estimate.

See the [integration guide and exact commands](phase6_integration.md), [equations](model_methodology.md), [rating method](rating_methodology.md) and [data dictionary](data_dictionary.md). Earlier phase reports describe their own smaller experiments.

## Coverage and exclusions

The run used [SportsDataverse hoopR](https://github.com/sportsdataverse/hoopR-nba-stats-data) play-by-play and possession archives with NBA Stats schedules, team scores, player game logs, traditional and advanced totals, tracking and hustle data. NBA Live denied the initial event and box requests. NBA Stats V3 alone did not supply the lineup evidence the original reconstructor required. Official regular-season game IDs restrict the archives to the evaluation population. No fictional rows entered these results.

The 11 seasons contain **12,472 eligible games out of 12,479 listed, 2,257,835 eligible possessions and 1,544 distinct players**. The audit checked 6,146,860 play-by-play events, including 594,537 substitutions. Counted possessions below include all provider-counted rows for scheduled games available in the archive, before exclusions. The player column counts unique IDs within each season.

| Season | Through | NBA games | Eligible games | Counted | Eligible | Players |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2016-17 | 2017-04-12 | 1,230 | 1,230 | 237,257 | 217,784 | 486 |
| 2017-18 | 2018-04-11 | 1,230 | 1,229 | 238,786 | 218,715 | 540 |
| 2018-19 | 2019-04-10 | 1,230 | 1,230 | 245,854 | 225,759 | 530 |
| 2019-20 | 2020-08-14 | 1,059 | 1,059 | 212,376 | 194,737 | 529 |
| 2020-21 | 2021-05-16 | 1,080 | 1,080 | 213,904 | 197,043 | 540 |
| 2021-22 | 2022-04-10 | 1,230 | 1,230 | 241,120 | 221,259 | 605 |
| 2022-23 | 2023-04-09 | 1,230 | 1,230 | 243,966 | 224,565 | 539 |
| 2023-24 | 2024-04-14 | 1,230 | 1,229 | 242,071 | 222,900 | 572 |
| 2024-25 | 2025-04-13 | 1,230 | 1,230 | 243,159 | 223,910 | 569 |
| 2025-26 | 2026-04-12 | 1,230 | 1,230 | 244,811 | 223,521 | 582 |
| 2026-27 | 2026-12-30 | 500 | 495 | 97,101 | 87,642 | 506 |

The full snapshots have 5,492 player-season rows and 47 predictors. There are 2,260 missing predictor cells, including rates with no attempts. No feature was absent for an entire completed season. Imputation and scaling belong inside the fitted pipelines. The partial 2026–27 season has no training snapshot or RAPM label here.

- Two historical games failed the final play-by-play score check, `0021700025` and `0022301202`. The current season also lost `0022600101` to a score conflict. The four December 31 games `0022600477` through `0022600480` were absent from both archives. The last three lacked player logs. The latest common date is December 30.
- Older feeds used 0–0 placeholders between scoring events. The validator treats these as missing and carries the preceding scoreboard forward. A stale period marker can roll back a score. The preceding live value must still reconcile with both official team boxes, player points and archive totals. Five neutral-site home/away assignments were corrected only when repeated matchup text, team abbreviations and the final scores agreed. Season audits list the affected game IDs.
- Scores reconcile **before** exclusions. Every eligible lineup has ten distinct players with verified team membership. Play-by-play and lineup archives share a supplier, so these checks cannot independently establish every substitution. The leading exclusion across seasons was 197,672 possessions with mid-play substitutions.
- **Sample selection matters.** In 2025–26, 20,935 rows had mid-possession substitutions. All exclusions together removed 21,290 counted rows, or 8.70%. Only 30,807 of 57,768 free throws remained. The provider's counted sample averaged 116.17 points per 100, compared with 112.04 on eligible plays. Dropping ambiguous trips changes the target by −4.13 points per 100. The validation season had a similar gap of 115.16 versus 111.46. A next experiment should reconstruct or model split free-throw trips separately.

## Chronology and selected settings

| Stage | Information and decision |
| --- | --- |
| Traditional RAPM | Select the penalty on whole-date splits in 2016–17, then hold α = 10,000 fixed for all season fits. Fit an unpenalized scoring intercept. |
| Player ML | Last test-origin training split has 2,499 pairs with targets from 2017–18 through 2023–24. The 378 validation pairs target 2024–25. Select by role MAE and refit on all 2,877 pairs. Forecast 2025–26 from the April 13, 2025 snapshot. |
| Statistical-only scoring | Ridge offense with α = 0.1 and LightGBM defense with 50 trees and 15 leaves. LightGBM has learning rate 0.05 and maximum depth 5. All three families were retuned independently. |
| Bayesian test initialization | Both priors use LightGBM with 50 trees and 15 leaves. Their features stop on April 14, 2024. The likelihood uses 2024–25 only. The free-intercept noise variance and penalty are both 14,430.62 in squared per-100 units. |
| Prior scales | 1,812 earlier out-of-sample errors from 599 players across target seasons 2019–20 through 2023–24. After the label-noise adjustment, SDs are 0.3843 offense and 0.3303 defense before playing-time multipliers. The 122 players without forecasts enter with zero mean and SD 4. |
| Dynamic validation | Eight balanced combinations on 163 game dates in 2024–25. Daily offensive variance 0.010, defensive variance 0.005, observation variance 17,098.95, aging strength 0.5, inactivity strength 0.25 and entrant variance 16. |
| Final benchmark | Select minimum possession RMSE on 2024–25. Predict October 21, 2025 through April 12, 2026 with frozen settings. Each date's full set of predictions precedes that date's updates. |
| Current ratings | Carry the final filter forward into 495 later verified games through December 30, 2026. These outcomes never enter selection or the held-out scores. |

The prior and the statistical-only model intentionally use different feature dates. The former must precede the Bayesian likelihood. Raw errors, sample sizes and the shrinkage assumptions for playing-time bands are in the saved model metadata. These estimates measure prediction error against regularized labels and can understate latent talent differences.

## Next-season player impact

This task compares forecasts with subsequent-season RAPM for 380 of 569 observation-roster players who reached 500 possessions on each side. Absences, departures and short seasons affect who can be scored. Each player gets one vote. All columns use the same 380 labels. Offense and defense are points added and prevented per 100 respectively.

| Model | Off MAE | Off RMSE | Def MAE | Def RMSE | Total MAE | Total RMSE | Total R² | Pearson | Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development mean | 0.4938 | 0.6419 | 0.4616 | 0.6108 | 0.7372 | 0.9471 | -0.0001 | — | — |
| Ridge | 0.4500 | 0.5725 | 0.4523 | 0.5832 | 0.6976 | 0.8763 | 0.1439 | 0.3902 | 0.3628 |
| Decision tree | 0.4596 | 0.5937 | 0.4601 | 0.6047 | 0.7173 | 0.9029 | 0.0910 | 0.3083 | 0.2349 |
| LightGBM | 0.4415 | 0.5633 | 0.4438 | 0.5789 | 0.6901 | 0.8591 | 0.1771 | 0.4300 | 0.3586 |
| Selected pair | 0.4500 | 0.5725 | 0.4438 | 0.5789 | 0.6859 | 0.8636 | 0.1686 | 0.4219 | 0.3860 |

The selected pair reduced total RMSE by 8.82% relative to development means. LightGBM alone had a smaller test offensive MAE and total RMSE. The prior validation choice stands. No test scores informed a new model or parameter choice. These estimated labels have shrinkage and sampling error. Comparing the numerical size of this table with possession scoring errors would be misleading.

## Held-out possession scoring

All six candidates use the same 223,521 rows across 1,230 games. Values are points per 100 eligible possessions. A two-point possession is 200 on this scale. Positive improvements mean lower error. A constant prediction has undefined correlations. Dynamic RAPM turns off aging and inactivity while retaining the Bayesian start and daily updates.

| Model | Validation RMSE | Test MAE | Test RMSE | R² | Pearson | Spearman | MAE gain | RMSE gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical mean | 120.2515 | 114.3666 | 119.9545 | -0.000023 | — | — | 0.0000% | 0.0000% |
| Traditional RAPM | 120.1998 | 114.2602 | 119.8976 | 0.000925 | 0.0329 | 0.0317 | 0.0930% | 0.0474% |
| Statistical ML | 120.2216 | 114.3219 | 119.9281 | 0.000417 | 0.0356 | 0.0361 | 0.0390% | 0.0220% |
| Bayesian RAPM | 120.2019 | 114.2662 | 119.9226 | 0.000509 | 0.0241 | 0.0250 | 0.0877% | 0.0266% |
| Dynamic RAPM | 120.1437 | 114.1840 | 119.8642 | 0.001482 | 0.0387 | 0.0376 | 0.1596% | 0.0753% |
| Full Court Index | 120.1428 | 114.1861 | 119.8615 | 0.001526 | 0.0392 | 0.0380 | 0.1578% | 0.0775% |

The full model's RMSE difference from the historical mean was −0.09296. Its 95% paired game-bootstrap interval was **−0.11257 to −0.07213** across 500 resamples. The corresponding MAE interval was −0.20430 to −0.15916. Whole games preserve dependence among possessions within a game. Repeated opponents, calendar dependence, model selection and refitting uncertainty remain outside the interval. Dynamic RAPM slightly beat the full model on test MAE. The fixed Bayesian fit trailed traditional RAPM on both errors. The full model explained about 0.15% of possession variance.

### Lineups and team games

These are conditional estimates given the observed rotations. The filter knows the ten players on the floor for each forecast. It does not forecast minutes, availability or starting units before tipoff. Lineup rows represent a team, game and unordered five. Net ratings require evidence on both sides, with harmonic-mean exposure. Team points allowed and opposing offense are the same observations with team labels reversed.

| Task | Groups | Mean RMSE | Full MAE | Full RMSE | R² | Pearson | Spearman | RMSE gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lineup offense | 37,661 | 49.301 | 36.401 | 49.081 | 0.0088 | 0.0942 | 0.1057 | 0.448% |
| Lineup points allowed | 37,595 | 49.522 | 36.338 | 49.307 | 0.0085 | 0.0927 | 0.1094 | 0.434% |
| Lineup net | 36,096 | 71.101 | 51.293 | 70.663 | 0.0123 | 0.1110 | 0.1227 | 0.616% |
| Team offense | 2,460 | 12.523 | 9.549 | 11.904 | 0.0946 | 0.3094 | 0.3004 | 4.947% |
| Team points allowed | 2,460 | 12.523 | 9.549 | 11.904 | 0.0946 | 0.3094 | 0.3004 | 4.947% |
| Team net | 2,460 | 17.490 | 12.647 | 15.891 | 0.1746 | 0.4207 | 0.4217 | 9.146% |

The relatively large 9.15% team-net improvement applies to aggregated eligible plays and actual rotations. It does not establish pregame score or win prediction accuracy.

### Windows and exposure

Prior minutes and prior possessions are ten-player averages from the previous season, with zero NBA exposure for unseen players. A player's prior possessions sum the two roles. The last three rows group lineup-game offensive efficiencies by their own sample size. Their exposure is used for diagnostics only. Brackets include the left boundary and exclude the right.

| Group | Window or range | Rows | Mean RMSE | Full MAE | Full RMSE | RMSE gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Calendar month | 2025-10 | 14,692 | 120.014 | 114.214 | 119.975 | 0.033% |
| Calendar month | 2025-11 | 40,017 | 119.975 | 114.169 | 119.876 | 0.082% |
| Calendar month | 2025-12 | 35,913 | 120.089 | 114.308 | 120.039 | 0.042% |
| Calendar month | 2026-01 | 42,097 | 119.853 | 114.275 | 119.785 | 0.057% |
| Calendar month | 2026-02 | 30,130 | 119.922 | 114.229 | 119.851 | 0.059% |
| Calendar month | 2026-03 | 43,144 | 119.821 | 113.970 | 119.695 | 0.105% |
| Calendar month | 2026-04 | 17,528 | 120.210 | 114.195 | 119.983 | 0.189% |
| Prior minutes | [0.0, 500.0) | 6,544 | 119.048 | 113.027 | 119.137 | -0.075% |
| Prior minutes | [500.0, 1500.0) | 137,114 | 119.979 | 114.242 | 119.880 | 0.082% |
| Prior minutes | [1500.0, ∞) | 79,863 | 119.986 | 114.186 | 119.888 | 0.081% |
| Prior possessions | [0.0, 500.0) | 254 | 116.097 | 109.865 | 115.455 | 0.553% |
| Prior possessions | [500.0, 1500.0) | 3,614 | 119.326 | 113.086 | 119.509 | -0.154% |
| Prior possessions | [1500.0, ∞) | 219,653 | 119.969 | 114.209 | 119.872 | 0.081% |
| Lineup offensive sample | [0.0, 5.0) | 21,054 | 76.870 | 62.890 | 76.716 | 0.201% |
| Lineup offensive sample | [5.0, 20.0) | 14,639 | 42.241 | 33.143 | 42.075 | 0.393% |
| Lineup offensive sample | [20.0, ∞) | 1,968 | 23.997 | 18.530 | 23.209 | 3.283% |

The full model trailed the baseline for groups below 500 prior minutes and between 500 and 1,500 prior possessions. Only 254 observations fall in the lowest prior-possession band. The JSON reports include every candidate and all metrics by group and season.

## Paired ablations

Each row shows the change when removing one component, with identical test observations and fixed parameters. Positive error changes favor keeping the component. The interval is the paired 95% game-bootstrap interval on the raw RMSE change.

| Removed | Δ MAE | Δ MAE % | Δ RMSE | Δ RMSE % | RMSE interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Measurement updates | 0.09263 | 0.08112% | 0.05664 | 0.04725% | 0.04241 to 0.07179 |
| Individual variance | 0.03844 | 0.03366% | -0.00236 | -0.00197% | -0.01107 to 0.00727 |
| ML prior means | 0.01756 | 0.01538% | 0.01114 | 0.00930% | 0.00938 to 0.01341 |
| Inactivity scaling | 0.00331 | 0.00290% | 0.00133 | 0.00111% | 0.00082 to 0.00194 |
| Aging drift | -0.00530 | -0.00464% | 0.00126 | 0.00106% | -0.00015 to 0.00267 |

- Measurement updates gave the clearest benefit. This variant keeps aging, elapsed time and new-player handling, while skipping all scoring innovations.
- Removing ML means sets them to zero and retains prior variances. The prior means and inactivity term helped slightly.
- Constant variance within each role, including missing players, improved RMSE a little but worsened MAE. The RMSE interval spans zero. Removing aging improved MAE and slightly worsened RMSE, with an interval also spanning zero.
- All MAE effects were below the existing descriptive 1% threshold. The test ablations identify open questions for a new validation period. They did not change the frozen configuration.

## Observed scoring uncertainty

The full model combines the forecast's joint player covariance with measurement variance per unit of exposure. It holds the scoring intercept fixed. Errors below are in percentage points and widths in points per 100. No calibration correction was learned from test data.

| Nominal | Validation coverage | Test coverage | Signed error | Absolute error | Mean width |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50.00% | 17.44% | 17.54% | -32.46 | 32.46 | 176.55 |
| 80.00% | 84.33% | 84.57% | 4.57 | 4.57 | 335.46 |
| 90.00% | 99.87% | 99.86% | 9.86 | 9.86 | 430.56 |
| 95.00% | 99.87% | 99.86% | 4.86 | 4.86 | 513.04 |
| 99.00% | 99.99% | 99.98% | 0.98 | 0.98 | 674.25 |

Mean standardized residual was 0.00325 and its standard deviation was 0.91581. Mean absolute coverage error was 10.55 percentage points. The standard deviation below one suggests excessive dispersion in aggregate. The central 50% interval severely undercovers, while the wider intervals overcover. The Gaussian shape is a poor match to zero-, two- and three-point outcomes, which together account for 219,060 of the test rows. The same pattern appeared in validation. A single scaling multiplier is unlikely to repair both tails and center. Evaluate a discrete scoring distribution or empirically calibrated aggregate intervals using fresh validation data. The player-impact intervals below describe a different source of uncertainty.

## Latest ratings and stability

The immutable reference uses 419 eligible players from the April 14, 2024 Bayesian snapshot, before validation began on October 22. Its overall mean is −0.1470 and population SD is 1.4362. Reference ID starts with `2de144cb08ba`. The original `clip(75 + 8 × z, 40, 99)` map and rounding are unchanged. No individual edits or external video-game targets were used.

The real export covers **5,068 player-date rows in ten snapshots**. On December 30, 2026, 317 of 506 players had 500 verified possessions in each role. The other 189 have provisional estimates and null ranks. The following distributions include the 317 eligible players.

| Rating | Mean | SD | Median | Min | Max | 90+ | 95+ | At 99 | At 40 | Either boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| offensive | 75.44 | 11.61 | 75 | 43 | 99 | 40 | 18 | 13 | 0 | 4.10% |
| defensive | 75.48 | 12.46 | 75 | 40 | 99 | 41 | 24 | 15 | 6 | 6.62% |
| overall | 75.80 | 11.65 | 76 | 40 | 99 | 42 | 21 | 11 | 1 | 3.79% |

| Rating | P1 | P5 | P10 | P25 | P50 | P75 | P90 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| offensive | 49.0 | 56.0 | 60.0 | 68.0 | 75.0 | 83.0 | 92.0 | 95.2 | 99.0 |
| defensive | 40.0 | 52.8 | 61.0 | 68.0 | 75.0 | 83.0 | 92.0 | 97.2 | 99.0 |
| overall | 47.0 | 57.0 | 61.0 | 68.0 | 76.0 | 84.0 | 92.0 | 95.2 | 99.0 |

Across 4,362 adjacent player-snapshot pairs, including provisional players and the offseason transition, absolute overall changes averaged 2.65 points, with a median of 2, maximum of 30 and 22.19% unchanged. Offense and defense changed by 3.02 and 2.65 points on average. Intervals vary in duration. At the end of the test season 9 of 444 eligible players hit 99, compared with 11 of 317 in the current partial season.

The latest eligible overall SD of 11.65 exceeds the eight-point reference scaling. Saturation hides the separation among the leaders. The median displayed 95% interval is 53 rating points among eligible players and 34 among the top 25. The first and second players' intervals overlap widely. Before changing the formula, compare a frozen multi-season **dynamic** reference at matched exposure and a robust scale on separate validation data. Revisit entrant uncertainty and role changes as well. No individual ordering should be treated as established player quality.

### Top 25 by unrounded estimated impact

Teams are the last recorded team in dated NBA logs. O, D, total and SD use points per 100. OR, DR and overall use the 40–99 display. The last column is a model-based 95% interval with clipping. This is a research leaderboard as of December 30, 2026.

| Rank | Player | Team | GP | O | D | Total | SD | OR | DR | Overall | Interval |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Zach Edey | MEM | 29 | 3.84 | 4.71 | 8.56 | 3.64 | 99 | 99 | 99 | 84–99 |
| 2 | Victor Wembanyama | SAS | 31 | 2.34 | 4.21 | 6.55 | 2.80 | 94 | 99 | 99 | 82–99 |
| 3 | Ajay Mitchell | OKC | 25 | 0.53 | 5.43 | 5.96 | 3.27 | 80 | 99 | 99 | 73–99 |
| 4 | Dylan Harper | SAS | 28 | 0.63 | 4.95 | 5.59 | 3.36 | 81 | 99 | 99 | 70–99 |
| 5 | Dyson Daniels | ATL | 32 | 2.07 | 3.46 | 5.53 | 2.71 | 92 | 99 | 99 | 77–99 |
| 6 | Derrick White | BOS | 31 | 2.69 | 2.47 | 5.16 | 2.71 | 97 | 99 | 99 | 75–99 |
| 7 | LaMelo Ball | MIN | 27 | 3.90 | 1.05 | 4.95 | 2.74 | 99 | 86 | 99 | 74–99 |
| 8 | Luka Dončić | LAL | 26 | 4.43 | 0.20 | 4.63 | 2.69 | 99 | 77 | 99 | 72–99 |
| 9 | Shai Gilgeous-Alexander | OKC | 31 | 3.76 | 0.82 | 4.59 | 2.71 | 99 | 84 | 99 | 72–99 |
| 10 | De'Aaron Fox | SAS | 22 | 3.55 | 0.99 | 4.54 | 2.78 | 99 | 85 | 99 | 71–99 |
| 11 | Cedric Coward | MEM | 34 | 3.67 | 0.44 | 4.10 | 3.34 | 99 | 80 | 99 | 62–99 |
| 12 | Stephen Curry | GSW | 19 | 3.62 | 0.19 | 3.81 | 2.86 | 99 | 77 | 97 | 66–99 |
| 13 | Cooper Flagg | DAL | 30 | 1.57 | 2.15 | 3.72 | 3.25 | 88 | 97 | 97 | 61–99 |
| 14 | Zuby Ejiofor | ATL | 26 | 1.45 | 2.26 | 3.71 | 4.57 | 87 | 98 | 96 | 47–99 |
| 15 | Neemias Queta | BOS | 30 | 1.62 | 2.02 | 3.64 | 2.79 | 89 | 95 | 96 | 66–99 |
| 16 | Morez Johnson Jr. | DAL | 30 | 0.46 | 3.10 | 3.56 | 4.31 | 80 | 99 | 96 | 49–99 |
| 17 | Paul George | BOS | 27 | 2.30 | 1.22 | 3.52 | 2.76 | 94 | 88 | 95 | 65–99 |
| 18 | Ausar Thompson | DET | 32 | 1.71 | 1.76 | 3.48 | 2.76 | 89 | 93 | 95 | 65–99 |
| 19 | Devin Vassell | SAS | 32 | 1.76 | 1.70 | 3.46 | 2.74 | 90 | 92 | 95 | 65–99 |
| 20 | Alex Caruso | OKC | 22 | 0.80 | 2.65 | 3.46 | 2.87 | 82 | 99 | 95 | 64–99 |
| 21 | Joan Beringer | MIN | 25 | 4.18 | -0.76 | 3.41 | 4.35 | 99 | 68 | 95 | 47–99 |
| 22 | Nikola Jokić | DEN | 31 | 2.80 | 0.53 | 3.33 | 2.77 | 98 | 81 | 94 | 64–99 |
| 23 | Donovan Clingan | POR | 33 | 1.37 | 1.92 | 3.29 | 3.12 | 87 | 95 | 94 | 60–99 |
| 24 | Jamal Murray | DEN | 30 | 3.94 | -0.69 | 3.25 | 2.75 | 99 | 68 | 94 | 64–99 |
| 25 | Daniss Jenkins | DET | 33 | 1.34 | 1.88 | 3.22 | 3.38 | 86 | 94 | 94 | 57–99 |

## Verification and performance

- **515 passed, 3 live tests deselected in 34.12 seconds.** The offline run included the two-game archive smoke test, real prediction and rating artifact checks, independent Bayesian and Kalman equations, the full fictional CLI and all prior regression tests. `pip check` found no broken requirements. No framework or environment upgrade was needed.
- The saved real ledger independently reproduced all 11 RMSEs. The reloaded test and update checkpoints had 447,431 and 535,073 processed possession IDs, respectively. Both covariances were symmetric and passed Cholesky checks. The full test filter took 16.47 seconds for 687 tracked players. Its 1,374-square matrix used 15,103,008 bytes. By December it held 756 players and 18,289,152 covariance bytes. These numbers describe the covariance arrays alone.
- The statistical and dynamic training stage took 162.53 seconds locally. Grouping identical designs reduced the validation filter from 223,910 observations to 58,862 update rows while preserving the original evaluation rows. The separate 650-player, 450-row synthetic benchmark took 0.097 seconds median per bounded update versus 0.243 seconds dense, across two repetitions. Peak traced allocations were 55.75 and 55.17 MiB. Maximum covariance disagreement was 1.03 × 10⁻¹⁴ or less. Timing depends on concurrent work.
- The coverage manifest SHA-256 is `baf18b00f9b5ebd1a424cf24b3695cbdf42c01c6e5a6349e8cd666fd99ddce8c`. See `models/phase6/real/selection.json` for the grid outcomes and `reports/phase6/real/test.json` for metrics, intervals and checkpoint paths. Use `reports/phase6/real/ratings.json` to find CSV and Parquet exports.

## Phase 7 decision

The offline data, training, checkpoint and rating interfaces are ready for engineering handoff. Public ranking or prediction claims would be premature. The priorities are to recover or separately model split possessions, evaluate more independent seasons, compare rating references at matched exposure and validate outcome and player uncertainty separately. Additional completed seasons should be reserved before changing the model. No API, database, interface or deployment work is included.
