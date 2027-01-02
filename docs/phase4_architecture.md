# Phase 4 architecture

Phase 4 starts with a forecast for each player and updates it with later possessions. A player with little lineup evidence tends to stay close to the forecast. Which teammates appeared together matters as much as the number of appearances. Players who always share the floor can have an uncertain split of a well-estimated joint effect.

See the [walkthrough](phase4_walkthrough.md) for training and loading and the [validation report](phase4_validation_report.md) for measured results. The available end-to-end demonstration is synthetic. Its players, uncertainty estimates and ratings have no NBA interpretation.

## Time and identity

`bayesian_inputs.load_inputs` calls Phase 3's `predict_priors` on the **full previous-season snapshot**. Starting with a labeled panel would reveal who qualified for a future RAPM label. The verified Phase 3 bundle supplies ordered features, version, training provenance and the last label date used in fitting or selection. A separate export from `statistical_inference.py` is unnecessary. Phase 4 opts into `allow_missing=True` so nonfinite forecasts reach the role-specific fallback. Ordinary Phase 3 inference still rejects nonfinite outputs.

`validate_snapshot` enforces one preceding regular season, one cutoff and compatible provenance. Dates must satisfy

```text
Phase 3 trained_through ≤ snapshot observation_date < first Phase 4 possession
last training date < first validation date ≤ last validation date < first test date
```

The first inequality allows labels available by the close of the observation day. The strict gap prevents the same games entering a forecast and its update. A timestamp alone cannot establish when backfilled source data was actually available. Real studies need archived, as-of inputs and recorded label availability.

The real path uses the Phase 1 caches and Phase 2 schedule, roster and possession checks. `filter_possessions` drops split possessions, malformed lineups, duplicate observations and other invalid records. `build_design_matrix` produces a sparse design with five offensive entries of +1 and five defensive entries of −1 per row. `build_target_vector` returns 100 times points divided by possessions. `build_sample_weights` returns possession counts. The current eligible rows each represent one possession.

## Model and sign convention

For N indexed players, let β contain N offensive effects followed by N defensive effects in the same player order. A positive defensive effect means points prevented. A lineup's expected points per 100 possessions equal the intercept plus its offensive effects minus its opponents' defensive effects. A player's total impact **adds** their two effects.

`build_prior_vector` places each forecast in its role slot. `prior_availability` tracks finite values by role. Missing or nonfinite means become zero on that side. `build_prior_variance` uses the square of the corresponding scale as a diagonal entry of D. The provisional offensive, defensive and missing scales are 1.5, 2 and 4. A missing side receives a larger scale and therefore less shrinkage in the varying model. A finite zero is a valid forecast.

With prior mean μ, positive diagonal D, weights W, intercept b and penalty α > 0, the fitted objective is

```text
(y − b1 − Xβ)ᵀ W (y − b1 − Xβ) + α (β − μ)ᵀ D⁻¹ (β − μ)
```

`train_bayesian_rapm` uses D = I. It subtracts Xμ from y, fits ridge with an unpenalized intercept, then adds μ to the estimated deviations. With μ = 0 this gives traditional ridge. `train_weighted_bayesian_rapm` uses the same adjusted target and scales each design column by its prior standard deviation. If S = √D, ridge on XS returns γ and the recovered coefficient is β = μ + Sγ. The possession weights apply to the residuals in both fits. The varying model additionally changes the penalty by coefficient.

A Gaussian interpretation assumes independent errors with variance σ²/wᵢ, a flat intercept prior and

```text
β ∼ Normal(μ, (σ² / α) D)
```

Thus D describes relative variances. Doubling α halves the effective prior covariance for fixed noise and D. The absolute scales depend on both the selected regularization and the estimated noise. This interpretation conditions on the statistical model, α, D and σ². It ignores uncertainty in how these inputs were estimated.

## Posterior and centering

`calculate_posterior_uncertainty` integrates out the free intercept. For s = Σwᵢ and q = Xᵀw it computes

```text
G = Xᵀ W X − q qᵀ / s
C = σ² (G + α D⁻¹)⁻¹
```

The sparse path forms the weighted cross-product and a rank-one correction. A positive-definite solve yields the full raw coefficient covariance, its diagonal and standard deviations. Possession rows stay sparse. Storing a dense 2N × 2N covariance costs quadratic memory and the direct solve takes cubic time in the coefficient count.

`possession_exposure` returns the absolute weighted column sums. Normalize each role's exposure to shares a and d. `center_posterior` subtracts each role's exposure-weighted mean from every coefficient in that role and transforms the full covariance with the same projection.

```text
T = block_diag(I − 1aᵀ, I − 1dᵀ)
β_centered = T β
C_centered = T C Tᵀ
b_centered = b + 5 (aᵀ β_offense − dᵀ β_defense)
```

Every complete five-on-five lineup keeps the same expected score. The centered covariance has two constrained directions and can legitimately be singular. For player i with defense slot j = N + i, `build_bayesian_ratings` uses

```text
total = β_centered[i] + β_centered[j]
variance(total) = C_centered[i,i] + C_centered[j,j] + 2 C_centered[i,j]
95% bounds = total ± Φ⁻¹(0.975) × √variance(total)
```

Those are marginal intervals for latent total impact. `create_player_ratings` adds exposure, prior availability, provenance and the original Phase 2 rating scale. Zero total maps to 78. The endpoints clamp to 40 and 99. Fewer than 500 possessions in either role triggers `insufficient_data`. That flag is a reporting convention.

## Selection and held-out scoring

1. `fit_and_evaluate` uses `chronological_split` to choose whole dates near 60%, 80% and 100% of cumulative game count. At least three distinct dates are required.
2. `make_fold` builds a `Fold` with a fitting-period index, aligned future design, responses, weights, prior and variance vectors. Temporary columns for debuting players are removed from the future matrix after their signed prior contribution and uncertainty are computed. Traditional RAPM gives them zero raw impact. Bayesian models use any available pre-period forecast. Varying-model predictive variance also includes their independent prior variance. These players enter a fitted roster only after they have fitting rows.
3. `select_penalties` calls `tune_bayesian_rapm` independently for traditional, uniform-prior and varying-prior fits. The minimum weighted validation RMSE wins each search. Ties retain grid order. The report identifies boundary winners.
4. `estimate_noise_variance` uses the varying model's validation residuals. Each squared residual is divided by the corresponding predictive variance at unit noise before averaging. Validation has already been used for selection, so its coverage is a development diagnostic.
5. Refit on training plus validation. `compare_rapm_models` calls `evaluate_rapm` to report weighted MAE and RMSE for each regression and the development weighted scoring mean on identical test rows. The saved model is the varying-prior fit through the last development day. The test ranking never determines what gets saved.

### Two distinct coverage checks

`predictive_variance` uses the **raw** covariance and fitting design. For a future row x with weight w and fitted weighted mean row x̄ = qᵀ/s, its variance is

```text
(x − x̄) C (x − x̄)ᵀ + σ²/s + σ²/w
```

The terms cover coefficient uncertainty, the free intercept and a new scoring observation. Add the variance for omitted debut slots separately. `interval_diagnostics` reports empirical coverage and mean full width for Gaussian bounds. Integer possession outcomes can make a nominal 95% interval conservative. Test predictive coverage concerns future scoring, while the synthetic latent check compares centered player estimates with known simulated effects using identical exposure shares.

`credible_interval_scale` supports a separate player-level development study. With independent reference impacts t, estimates m, model variances v and known label-error variances u, estimate the variance multiplier as the mean of `((t − m)² − u) / v`. Omit u only for exact truth. Freeze that multiplier before a new evaluation period. When comparing to noisy labels, include their independent error variance in the evaluated intervals. The CLI makes no automatic adjustment based on synthetic truth or final test coverage.

## Phase 5 handoff

The [Phase 5 pipeline](phase5_architecture.md) consumes the raw posterior, covariance and scoring intercept. It verifies the earlier evidence, imports the exposure and initializes processed possession IDs. It then starts filtering strictly after this cutoff.

The [saved run](phase4_walkthrough.md#read-a-saved-run) is one static snapshot. Its observation date is the inclusive end of the development games. The earlier prior date and UTC artifact creation timestamp have separate meanings. Treat the combination of run ID, provenance, season, cutoff, model version and player ordering as part of the state.

For a future consumer, keep the centered posterior and full cross-player covariance together. Align both coefficient halves and both covariance axes by stable player ID when changing rosters. Use raw arrays with the original design convention for likelihood calculations. Centering removes information about role means. Do not invert the centered covariance as though it had full rank. Any later update must exclude all games already used in this snapshot. Phase 4 supplies no transition model, process variance or time update.
