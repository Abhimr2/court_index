# Reading a Court Index rating

A rating summarizes a player's estimated contribution relative to a fixed historical population. To compare two players, start with their unrounded impacts and uncertainty, then check sample quality. Use [the validation report](phase6_validation_report.md) for the measured distribution, coverage and exclusions in the historical run.

## How a player gets a number

1. The dynamic state stores offensive impact and defensive impact in points per 100 possessions. A positive offensive value means more points scored. A positive defensive value means fewer points allowed. The two values add to give total impact.
2. For reporting, Court Index subtracts each role's possession-weighted league mean and applies the corresponding transformation to the covariance. It adjusts the scoring intercept to preserve matchup forecasts. These operations take place in a reporting copy.
3. `phase6_ratings.fit_reference` takes **one snapshot**, from one season, strictly before the evaluation cutoff. Each eligible player contributes once. It calculates three means and three population standard deviations (`ddof=0`) on the eligible players' offensive, defensive and total impacts. Each player has equal weight in this step.
4. `rating_conversion.calculate_component_ratings` applies the matching pair of reference statistics to each role. Overall uses the distribution of total impact, so averaging the two component ratings would give a different quantity.

```text
total = offensive_rapm + defensive_rapm
z = (impact - reference_mean) / reference_std
display = round_to_even(clip(75 + 8 × z, 40, 99))
```

The reference mean maps to 75, one standard deviation above it maps to 83, and three above it maps to 99. A rating of 91 means about two reference standard deviations above the mean. Winning probabilities and percentile ranks require separate calculations. The upper bound begins at +3 standard deviations and the lower at −4.375 before rounding. Rounding also maps values just inside the boundaries onto them.

## Eligibility and ordering

The historical run uses the Bayesian posterior at the end of 2023–24, before the 2024–25 validation season. Test and subsequent updates use the same scale. The default threshold is at least **500 verified possessions on offense and 500 on defense** in the active season. A returning player's earlier evidence influences the state, while eligibility starts fresh each season. Games, minutes and the last recorded team come from season game logs as of that date.

An existing insufficient-sample or provisional flag also disqualifies a row. A real reference needs at least 25 eligible players and a synthetic one at least two. Every component needs a finite, positive standard deviation. The threshold is a reporting convention, with no guarantee of precision.

`rate_history` keeps provisional rows and sets all three ranks to null for them. Eligible players are ranked within each date, separately by descending offensive, defensive and total impact. Exact impact ties share the best rank in the tie, so ranks can run 1, 1, 3. A displayed tie can mask two distinct estimates. Player ID is a deterministic ordering key for equal total impacts. Sorting by the rounded rating loses information.

## Intervals

For one player's centered offensive and defensive coordinates `o` and `d` in the same covariance matrix `P`, the total impact standard deviation is

```text
total_std = sqrt(P[o,o] + P[d,d] + 2 × P[o,d])
impact_endpoints = total ± 1.95996 × total_std
```

Both endpoints pass through the same fixed overall conversion. `rating_interval_width` is the integer upper endpoint minus the lower endpoint. Positive cross-role covariance widens the latent interval, and negative covariance narrows it. A player near 99 can have an artificially narrow displayed interval because values above the cap map to 99. Read `total_std` alongside the displayed interval.

These are approximate 95% Gaussian intervals for latent player impact, conditional on the fitted model, input lineups and fixed reference. The calculation omits uncertainty about the reference itself, hyperparameter selection and model bias. A prediction for an observed scoring outcome also needs possession noise. The scoring coverage table cannot establish 95% coverage for unobserved player talent.

## Keeping updates comparable

`reference.json` records the scale version `courtindex-z-v1`, formula, exposure threshold, source season, reference date, cutoff, eligibility counts, provenance, distribution, population checksum and reference ID. Reuse `load_reference` across updates. The loader checks the version, mode, formula and checksum. The writer rejects a different reference in an existing directory. A changed scale or reference population needs a new output location and an explicit comparison to the preceding version.

`ratings.parquet` preserves types and `ratings_export.csv` provides a portable view. Use the Phase 6 export for this scale. Earlier checkpoint display fields are replaced during conversion. Select a single `rating_date`, filter `is_provisional == False`, and order by `overall_rank` before reading a leaderboard.

`distribution.json` separates all players and eligible players for each snapshot. It records mean, population standard deviation, median, range, percentiles, counts at 40 and 99, counts at or above 90 and 95, and the share at either boundary. Its stability section compares the same player at adjacent exported dates, including provisional rows. It reports the pair count, mean, median and maximum absolute integer change, and fraction unchanged. It skips gaps and does not normalize by elapsed days. A changing player pool, lower exposure or expanding posterior variance can change this summary.

Persistent saturation deserves investigation. First compare eligible and provisional distributions and examine unrounded impacts and interval widths. Then compare possible scale factors or robust reference statistics on a separate development period. Any new formula would need versioning and fresh evaluation. The initial conversion makes no player-specific adjustments and uses no game-vendor labels.
