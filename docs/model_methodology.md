# From a basketball possession to a player estimate

Court Index asks two different questions. **Future player impact** asks how closely last season's statistics predict a player's next-season regularized adjusted plus-minus (RAPM). **Scoring efficiency** asks how many points a team will score per 100 possessions given the ten players on the court. The first has a noisy, estimated label. The second has an observed outcome. Keep their errors in separate tables.

For exact run settings and results see [the validation report](phase6_validation_report.md). For table definitions see [the data dictionary](data_dictionary.md).

## 1. Draw the time line first

For the historical 2025–26 test, the last validation season is 2024–25. The three dates below explain which data enter which estimator.

| Information available | Permitted use |
| --- | --- |
| Through 2023–24 | Forecast player effects for 2024–25 from 2023–24 features and earlier completed labels. |
| Through 2024–25 | Combine those forecasts with 2024–25 possessions to initialize the Bayesian state for the next season. Separately, use the 2024–25 statistical snapshot to forecast 2025–26 player impact. Select dynamic settings using validation forecasts made before observing each day's outcomes. |
| During 2025–26 | Score the frozen candidate definitions. Dynamic models can consume an earlier test day's results after predicting that day. They cannot use a later outcome or retune from test errors. The completed 2025–26 RAPM labels serve only to score the player forecasts for that season. |

The extra season of separation in the Bayesian path matters. Building a prior from 2024–25 statistics and then treating 2024–25 possessions as fresh independent evidence would count much of the same information twice. The statistical-only forecast and the Bayesian starting state therefore have different histories. A later partial season is an update, separate from the held-out historical benchmark.

## 2. Build the scoring equation

`phase6_sources.validated_possessions` matches archived plays to NBA schedules, team totals and player logs. It checks both teams' final scores **before** excluding ambiguous rows. A game can reconcile while individual possessions remain unusable. Dropping possessions with substitutions during play, ambiguous point attribution or inconsistent actors changes the sample. Measured efficiency applies to eligible plays. The excluded plays can differ systematically, especially during free throws.

For `N` players, `matrix_builder` produces a sparse matrix with `2N` columns. The player ID map determines the column order. Each row `x` contains five `+1` entries in the offense block and five `−1` entries in the defense block. Every other entry is zero. For `w` possessions with `p` points,

```text
y = 100 × p / w
predicted_rate = b + x β
               = b + sum(offensive impacts) − sum(opposing defensive impacts)
expected_points = predicted_rate × w / 100
```

One two-point basket has outcome 200 on this scale. A prediction of 112 over 25 possessions means 28 expected points. A defender with +2 suppresses the opposing scoring rate by two. That same +2 adds to the defender's own total player impact. A team's defensive rating measures points **allowed**, so its lineup net rating subtracts the opponent's scoring rate.

## 3. Fit traditional RAPM and construct labels

`rapm.train_rapm` minimizes the weighted sum of squared rate residuals plus `α × βᵀβ`. The intercept `b` is free. Larger penalties pull effects toward zero, which helps when teammates share most of their minutes. With no supplied penalty, the first development season is split at whole game dates near 60% and 80% of games. The lowest weighted validation RMSE determines the penalty, with a bounded grid expansion at an edge. The penalty is then fixed across seasonal label fits. The internal early-season split and the final held-out season serve different purposes.

Player reports subtract separate exposure-weighted offensive and defensive means. Adding `5 × (offense_mean − defense_mean)` to the intercept preserves fitted lineup rates. The covariance must undergo the same centering transformation on **both** axes. Keep the raw mean, covariance and intercept together for state updates.

`phase6_data.fit_labels` also estimates sampling noise in these shrinkage targets. Let `Xc` be the design after weighted column centering, `W` the diagonal matrix of exposures, `p` the number of coefficients and `n` the number of rows.

```text
G = Xcᵀ W Xc
A = (G + α I)⁻¹
residual_df = n − 1 − p + α² × sum(Aᵢⱼ²)
s² = sum(w × residual²) / residual_df
sampling_covariance = s² × (A − α A²)
```

The last expression follows from `A G A`. Its centered diagonal estimates the variance of repeatedly fitting ridge to noisy outcomes on the same design. This differs from a Bayesian posterior variance. The approximation assumes independent errors with variance proportional to `1 / w`. It omits shrinkage bias, changing roles, correlated possessions and lineup measurement error. A fitted label remains an imperfect proxy for player talent.

## 4. Forecast future player impact

`phase6_statistical.fit_historical_models` advances one target season at a time. It first builds features for the entire observation roster. It matches labels by stable player ID only for fitting or scoring. The default target floor is 500 verified possessions on each side. Players who leave the league or rarely play next season can receive a forecast and have no scorable label. This selection limits generalization.

At each origin, the most recent earlier labeled season is validation. Older labeled seasons form training. At least two earlier labeled periods are necessary. `statistical_model.tune_model` uses a predefined chronological split and negative MAE in scikit-learn, so the largest search score gives the smallest validation error. Each role selects its family separately.

| Family | Preprocessing in the fitted pipeline | Default real-data search |
| --- | --- | --- |
| Ridge | Median imputation and standardization | Alpha 0.1, 10, 100, 1000 |
| Decision tree | Median imputation | Depth 3 or 6, minimum leaf size 10 or 30 |
| LightGBM | Native missing-value handling | 50 or 120 trees, 7 or 15 leaves |

The search fits preprocessing inside each training fold. It refits each family's best pipeline on training plus validation and verifies the selected predictions after reload. Search and estimator parallelism are bounded. A failed or nonfinite candidate raises an error. The baseline uses development target means. Total-impact evaluation sums the offensive and defensive predictions and labels before computing error. Correlated predictors such as per-minute and per-possession scoring can redistribute ridge coefficients. Their magnitudes have no direct causal interpretation.

## 5. Update the statistical prior with lineup evidence

`build_prior_vector` looks up means by player ID and role. Missing forecasts receive a neutral mean and a deliberately broader standard deviation, the larger of 4 and twice the largest available role scale. `build_prior_variance` squares those standard deviations.

Only completed, earlier out-of-sample forecast errors can calibrate priors. For at least two real target seasons and 100 distinct players with usable noise estimates, the estimator takes the square root of the role's historical mean squared error minus mean label sampling variance. Both corrected variances must be positive. Otherwise the recorded proxy uses uncorrected historical RMSE, which includes label noise. A forecast with no usable error history has no empirical scale. The correction assumes approximately independent forecast and label errors. Bias in regularized labels can break that assumption.

The real-data model adjusts each available role variance using previous-season minutes. It groups known minutes below 500, from 500 to under 1,500 and at least 1,500. For a group of size `n`, the multiplier is `(sum(group squared errors) + 50 × global MSE) / ((n + 50) × global MSE)`. All errors come from earlier forecasts for that role. The 50 extra observations shrink sparse groups toward a ratio of one. This uses raw error ratios even when the common role scale uses a noise correction. The result is a coarse exposure adjustment. It cannot identify uncertainty unique to one player. The constant-variance ablation uses a common variance within each role, including for missing forecasts.

With prior mean `m` and diagonal variance matrix `D`, the Phase 4 fit solves

```text
minimize   sum(w × (y − b − Xβ)²) + αB × (β − m)ᵀ D⁻¹ (β − m)
P = σ² × (G + αB D⁻¹)⁻¹
```

`train_weighted_bayesian_rapm` subtracts `Xm`, scales each sparse column by its prior standard deviation, solves ridge and transforms back. `calculate_posterior_uncertainty` eliminates the intercept by weighted centering and solves in coefficient space. A small variance means greater precision and stronger shrinkage. When `αB = σ²`, `D` is the Gaussian prior covariance. Otherwise the implied prior covariance is `σ² D / αB`. The traditional ridge penalty, player-feature ridge penalty, prior variance and observation noise have separate meanings.

## 6. Predict before updating each day

`phase6_dynamic` starts from the raw Bayesian posterior, scoring intercept, player map, exposure, previous appearance dates and processed observation IDs. It rejects repeated evidence and out-of-order dates. For elapsed time, `kalman_predict` adds age-dependent drift to the mean and process variance to the covariance diagonal. Age comes from the earlier observation period and advances by elapsed days divided by 365.25. A missing age contributes no drift. Inactivity increases variance across the 7, 30 and 90 day thresholds. Missing appearance history has a neutral multiplier.

A returning player retains the existing state. A newcomer enters at zero mean with a separate variance. Appending to the offensive block shifts every old defensive coordinate. `expand_state` moves both covariance axes, means and exposures together.

For a day with design `H`, prior moments `m, P` and noise `R = diag(σ² / w)`,

```text
forecast = b + H m
S = H P Hᵀ + R
K = P Hᵀ S⁻¹
updated_mean = m + K (y − forecast)
updated_P = (I − KH) P (I − KH)ᵀ + K R Kᵀ
```

Every forecast for that day is fixed before any of those outcomes updates the state. Repeated identical design rows on that date reduce to their total weight and weighted mean for conditioning. This preserves the Gaussian update while retaining the original rows for scoring. The code solves bounded blocks, uses the Joseph covariance update, restores symmetry and checks positive semidefiniteness with a numerical tolerance. The full coefficient covariance still needs quadratic memory in player count. No season-wide possession-by-possession covariance is needed.

The default dynamic search tries eight balanced combinations of offensive and defensive process variance, noise, aging strength and inactivity strength. It selects the smallest possession-weighted validation RMSE. This compact design confounds some interactions. It cannot establish the best setting over all possible combinations. The state stores cumulative exposure for centering. The reporting layer applies separate season-specific eligibility rules.

## 7. Compare forecasts on identical observations

`phase6_metrics.evaluate_forecasts` uses one row per eligible outcome with all candidate predictions attached. It rejects incomplete or duplicate rows. MAE and RMSE use possession weights, as do R², Pearson correlation and Spearman correlation with weighted midranks. A constant target makes R² undefined and either constant vector makes correlations undefined. Improvement is `100 × (baseline_error − model_error) / baseline_error`. A zero denominator yields a missing percentage.

For each game and team, lineup aggregation groups by the unordered five players. It sums predicted or observed points and divides by exposure before returning to per-100 units. Net requires both offensive and defensive samples and uses the harmonic mean of their exposures. Team-game estimates condition on observed rotations. They do not model pregame lineup choices. Monthly errors and exposure groups help locate failures that a pooled score can obscure.

A paired bootstrap draws whole games with replacement, applying the same draw to every model, then recomputes errors. The 2.5th and 97.5th percentiles bound the estimated error difference. Fewer than ten games skips this diagnostic. Dependence across games and uncertainty from model selection remain outside it. A positive ablated-minus-full error means removal hurt that metric. The one-percent MAE interpretation threshold is descriptive. Compare the raw differences and intervals before judging a component.

## 8. Check calibration separately

For a fixed scoring intercept the row's observed-outcome variance is `x P xᵀ + σ² / w`. The quadratic form retains cross-player and cross-role terms. Treating the intercept as fixed omits uncertainty in the league scoring environment. Standardized residuals are `(actual − forecast) / predicted_std`. Means away from zero suggest bias. A spread above one suggests underestimated dispersion, and below one suggests overestimated dispersion.

Coverage at 50%, 80%, 90%, 95% and 99% compares observed rates to central Gaussian intervals. Signed error equals empirical minus nominal coverage. The report also gives absolute errors and average widths. A single possession has discrete, highly non-Gaussian outcomes. Even a residual standard deviation close to one can coexist with poor coverage at individual levels. Check the complete curve. These diagnostics address observed scoring, while [rating intervals](rating_methodology.md) address latent player impact.
