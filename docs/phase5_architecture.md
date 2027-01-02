# Phase 5 architecture

A CourtIndex state estimates each player's offensive and defensive impact at the end of a calendar day. The next day's lineups can be scored using this state before their points are observed. A day with no new scores still changes uncertainty through elapsed time.

The [walkthrough](phase5_walkthrough.md) shows how to train, resume and inspect a run. The [validation report](phase5_validation_report.md) records measured results and the limitations of the synthetic example.

## From Phase 4 to the first forecast

1. `dynamic_inputs.load_dynamic_inputs` loads a verified [Phase 4 bundle](phase4_architecture.md) in the requested mode. For the synthetic example it regenerates the earlier fictional possessions from saved seeds. Real mode reads the eligible Phase 1 caches through the Phase 2 loader and checks the possession hashes and schedule against the Phase 4 run.
2. `initialize_from_phase4` takes `raw_posterior`, `raw_covariance`, `raw_intercept` and the saved player order. It verifies the cutoff, exposure and roster. Recomputing the original ridge fit checks that the supplied evidence can reproduce the saved mean and intercept. The filter starts directly from the saved posterior, with the earlier possession IDs marked as processed. No earlier score is applied to that posterior again.
3. `initialize_state` copies the mean, covariance and index, checks dimensions, symmetry and positive semidefiniteness, and sets the state date. Integrated runs also reconstruct cumulative role exposures and last appearances from eligible rows through the cutoff. An appearance means inclusion in an eligible lineup. Missing or excluded games can therefore affect inferred inactivity.
4. `build_batches` groups strictly later observations by game date. Each batch carries a sparse Phase 2 design `H`, outcome vector `y`, weights, player index, provenance and identifiers derived from game and possession IDs. Repeated observations or possessions, conflicting game dates and reused evidence are rejected. Calendar dates are timezone-free. Artifact creation timestamps use UTC.

### Identity and scoring units

For N players, `player_index[player_id] = i` maps offense to position i and defense to N + i. The state mean m has length 2N. The covariance P is 2N × 2N and includes relationships among different players and roles. The scoring intercept b stays fixed in raw coordinates. The filter uses the Phase 4 coefficient covariance and treats b as a fixed estimate. Its forecast intervals do not propagate separate intercept uncertainty.

Each basketball row has five offensive +1 entries and five opposing defensive −1 entries. Defense measures points prevented. Expected scoring is b + Hm. Total player impact adds the two player effects. All effects and the observation target use points per 100 possessions. If a row contains w possessions, y = 100 × points / w and the observation variance is r / w. The current eligible possession rows each have weight one.

`expand_state` appends new IDs on their first observed date, after propagating the previous roster. This avoids process noise from a period when the entrant was absent from the state. If N becomes M, existing defense slots move from N + i to M + i on **both covariance axes**. All existing covariances survive. Entrants start at zero raw effect, zero exposure and zero covariance with other slots. Their initial variance per role uses the Phase 4 effective missing-prior variance, equal to its prior variance multiplier times the squared missing scale. An entrant receives no benefit from a future appearance.

## Prediction over elapsed time

`kalman_predict` uses an identity transition and independent daily process innovations. Over a gap from s to t it computes

```text
m⁻ = m + drift(s, t)
P⁻ = P + diag(q ⊙ variance_days(s, t))
```

The first N entries of q are the offensive process variance per day. The others are the defensive process variance per day. Both use squared RAPM units per day and may be zero. Positive process variance lets later observations move the estimates more after long gaps. Existing off-diagonal entries remain intact. A zero-day prediction preserves both moments. A negative gap is invalid.

### Aging

`get_aging_rates` returns annual point changes at a given age. `build_aging_vector` arranges these changes by player and role. The default rates are provisional assumptions.

| Age | Offense per year | Defense per year |
|---|---:|---:|
| Under 23 | +0.8 | +0.5 |
| 23 through 25 | +0.4 | +0.25 |
| 26 through 29 | 0 | 0 |
| 30 through 33 | −0.3 | −0.4 |
| 34 and older | −0.6 | −0.8 |

`dynamic_adjustments.transition_adjustments` divides the elapsed period at each relevant birthday. It adds each band's annual rate times days in that band, multiplies by `aging_strength`, then divides by 365.25. A player turning 26 halfway through a gap receives the younger rate only for the first part. February 29 anniversaries use February 28 in years without a leap day.

A known birth date takes precedence. The numerical age fallback uses the age at the starting state, advancing by elapsed days divided by 365.25. Missing age information gives zero drift. A zero strength disables the adjustment.

### Inactivity

`get_inactivity_multiplier` and `build_inactivity_vector` describe point-in-time multipliers. The transition integrates the following provisional schedule using only the last appearance known at the start of the gap.

| Days since last appearance | Multiplier |
|---|---:|
| 0 through 7 | 1.00 |
| Over 7 through 30 | 1.25 |
| Over 30 through 90 | 1.50 |
| Over 90 | 2.00 |

For each span of d days in a band with multiplier f, add d × (1 + `inactivity_strength` × (f − 1)) to the variance days for each role. For example, ten days immediately after playing give 7 + 3 × 1.25 = 10.75 variance days at strength one. A missing appearance history or zero strength gives ordinary elapsed days. Inactivity alone never lowers a player's mean. An appearance dated after the starting state is invalid.

These two adjustments have distinct effects. Aging changes the expected ability. Inactivity increases process uncertainty, and has no effect on a role whose process variance is zero.

## Conditioning on scores

For a fixed date, `kalman_update` conditions on independent weighted Gaussian observation errors. With R = diag(r / w) and r strictly positive, each update uses

```text
innovation     v = y − (b + Hm⁻)
innovation cov S = HP⁻Hᵀ + R
gain           K = P⁻Hᵀ S⁻¹
posterior      m = m⁻ + Kv
               A = I − KH
               P = A P⁻ Aᵀ + K R Kᵀ
```

The last line is the Joseph covariance update. The code solves S Kᵀ = HP⁻ and symmetrizes P after each block. It avoids explicitly inverting S.

### Why bounded updates work

The dense reference constructs an observation covariance for every row on a date at once. The integrated update keeps sparse lineup rows and conditions on at most 64 rows at a time by default. Within one date, elapsed time, drift and process noise are applied exactly once. Conditional independence of row errors makes the successive Gaussian updates equivalent to conditioning on the combined matrix, up to roundoff. Accuracy of this equivalence depends on the diagonal observation-error assumption.

The implementation sets L = P⁻ − K(HP⁻) and computes P = L + (KR − LHᵀ)Kᵀ. Expanding the expression recovers Joseph form. The full cross-player covariance remains available at every step.

For n observations, p = 2N state coordinates and block size B, dense observation covariance alone requires O(n²) memory and a dense solve costs O(n³). Bounded updates use O(p² + Bp + B²) working storage besides inputs and outputs. A dense upper bound on update work is O(n p² + n Bp + n B²). Sparse lineup multiplication takes advantage of ten active slots per basketball row. The dense state itself still grows quadratically with roster size. Checkpoint positive-semidefiniteness checks can take O(p³). `benchmark_dynamic.py` compares one weighted update to the original dense calculation.

## Walk-forward evaluation

`walk_forward` is shared by `run_dynamic_model` for trajectories and `evaluate_dynamic_model` for forecast metrics. Each complete date follows this order.

1. Validate the date, identifiers, mode, dimensions, targets and weights.
2. Predict the old roster through the new date and append any debutants.
3. Score **every row on the date from the same predicted state**. Internal update blocks cannot influence these predictions.
4. Incorporate the day's scores. Increase exposure and update the last appearance for players actually observed. Record the filtered rating snapshot when requested.

The next date may use the newly observed scores. This measures one-date-ahead forecasts conditional on supplied lineups. A post-update rating on date t cannot be used as a pregame forecast for t.

`score_batch` records weighted absolute and squared error sums. `summarize_scores` pools them across dates before computing MAE and RMSE. For each dynamic row h, the predictive variance is hP⁻hᵀ + r/w. The nominal 95% interval uses the normal quantile times its square root. Coverage is the weighted fraction of observed outcomes inside those intervals. The mean width uses the same weights. These diagnostics depend on the Gaussian approximation to discrete scores.

### Which observations determine parameters

Eligible dates after the initial cutoff are split chronologically into thirds. Remainder dates go to development. Each part needs at least one date. `tune_dynamic_model` starts each candidate from the same Phase 4 state, incorporates development observations and scores only validation dates. `dynamic_evaluation.select_models` picks minimum weighted validation RMSE independently within each of four groups. Exact ties retain the original grid order.

| Variant | Aging strength | Inactivity strength |
|---|---|---|
| `dynamic` | Zero | Zero |
| `aging` | Positive | Zero |
| `inactivity` | Zero | Positive |
| `full` | Positive | Positive |

`static_scores` refits traditional and Bayesian RAPM once using all eligible evidence through the end of validation and the corresponding Phase 4 penalties. The Bayesian fit begins with the original statistical priors, so the Phase 4 evidence enters once. It remaps both coefficient halves by ID. Both static methods keep the resulting fits fixed throughout testing and give a test-only entrant zero raw impact.

All six methods have the same information cutoff when testing begins and predict the same later rows. Only the dynamic methods learn from previously scored test dates. Test errors never select the grid, variants or strengths. The two static comparisons report point errors. Dynamic predictive intervals are distinct from the player credible intervals below.

## Reporting a comparable rating

The persistent state remains in the original raw coordinates. `dynamic_artifacts.report_state` constructs a separate reporting view. With a and d the cumulative role exposure shares and 1 a vector of ones, it uses

```text
T = block_diag(I − 1aᵀ, I − 1dᵀ)
m_centered = Tm
P_centered = TPTᵀ
b_centered = b + 5(aᵀm_offense − dᵀm_defense)
```

For complete five-on-five lineups this preserves the scoring prediction. The exposure-weighted role means are zero at each date. As exposure changes, the reference population can move even if an individual player's raw effect stays fixed.

`state_to_dataframe` summarizes whichever coordinates it receives. With i the offense slot and j = N + i, total variance is Pᵢᵢ + Pⱼⱼ + 2Pᵢⱼ. The table's lower and upper bounds are marginal 95% Gaussian credible bounds for centered total RAPM. CourtIndex applies the existing 40–99 curve to the mean total. Zero impact maps to 78. Fewer than 500 eligible possessions on either side triggers the `insufficient_data` flag.

## Future consumers

For Phase 6, retain an untouched later evaluation period and keep each forecast's pre-update cutoff, supplied lineup, weight, model configuration and outcome aligned. Compare against the static and reduced dynamic models on identical evidence. Evaluate coverage by exposure, absence duration and age, with enough independent seasons to study model error and the effect of dependent possessions. Estimating aging curves or inactivity multipliers requires genuine dated player histories, reliable appearance data and historical forecasts. Fit or choose adjustments on development data and check them on later dates. A short synthetic run cannot validate those assumptions.

For Phase 7, the [checkpoint contract](phase5_walkthrough.md#read-a-checkpoint) supplies an auditable source for future readers. Keep synthetic and real data isolated and key lookups by run, stable player ID and as-of date. The historical table contains marginal summaries at each date. Only a saved checkpoint supplies the full joint covariance at its own cutoff. Earlier joint states require an earlier checkpoint or a deterministic replay. No Phase 6 evaluation service or Phase 7 backend is implemented here.
