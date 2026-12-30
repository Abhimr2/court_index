# CourtIndex Phase 3 data guide

**Start with the synthetic file to develop your code.** It contains 2,520 rows, 47 numeric predictors, two fictional outcomes and nine metadata columns. There are currently **zero labeled NBA rows**. The real 2024–25 file lets you inspect genuine feature distributions and missing values separately.

## Files and dimensions

All paths below are relative to the CourtIndex repository root. Run `pwd` there to get the absolute root. On the original machine this is `$HOME/court_index`.

| Purpose | Dataset path | Shape |
|---|---|---:|
| Synthetic development | `data/processed/phase3-synthetic/phase3-synthetic.parquet` | 2,520 × 58 |
| Real NBA observations only | `data/processed/player-features/2024_25/regular_season/player-features.parquet` | 569 × 53 |
| Future real labeled data | `data/processed/phase3-training/phase3-training.parquet` | Not generated. Subsequent-season RAPM is missing. |

Each Parquet file has a matching JSON sidecar in the parallel `data/metadata/` tree. For example, the development sidecar is `data/metadata/phase3-synthetic/phase3-synthetic.metadata.json`. It contains the feature and target lists in order, the calendar windows, the column-level missing counts, a checksum and the generation seed or source hashes. The files under `data/` stay out of Git.

## Load the development table

From the project root, activate the virtual environment with `source .venv/bin/activate`. Run the following Python in that environment.

```python
from pathlib import Path

from feature_builder import DATE_COLUMNS, TARGET_COLUMNS
from feature_engineering import FEATURE_COLUMNS
from utils import load_cached_dataset, metadata_path, read_metadata

path = Path("data/processed/phase3-synthetic/phase3-synthetic.parquet")
df = load_cached_dataset(path)
if df is None:
    raise ValueError(f"Missing or invalid dataset or sidecar at {path}")

meta = read_metadata(metadata_path(path))
assert meta["is_synthetic"] and df["is_synthetic"].all()
assert meta["feature_columns"] == list(FEATURE_COLUMNS)
assert meta["target_columns"] == list(TARGET_COLUMNS)
assert (df["observation_date"] < df["target_start_date"]).all()

X = df.loc[:, list(FEATURE_COLUMNS)].astype("float64")
y = df.loc[:, list(TARGET_COLUMNS)]
periods = df.loc[:, ["season", "target_season", *DATE_COLUMNS]]
print(X.shape, y.shape, periods.drop_duplicates().shape)
print(X.isna().sum().loc[lambda counts: counts > 0])
```

With seed 42 the printed shapes are `(2520, 47)`, `(2520, 2)` and `(8, 6)`. The float conversion retains missing values as NaN. Neither imputation nor scaling has been applied. To work on a single output, select `y["target_offensive_rapm"]` or `y["target_defensive_rapm"]`.

If you copied just the Parquet file elsewhere, `pandas.read_parquet(path)` can open it directly. Use the feature list below or the accompanying JSON to select the columns. The repository loader additionally verifies the file against its sidecar.

## What one row means

The key is `(player_id, observation_date)`. A player can appear in multiple seasons. The observation includes the full regular season through the end of the cutoff date. The label comes from the immediately following regular season. All four dates are inclusive calendar dates.

| Column outside the predictors | Meaning |
|---|---|
| `player_id` | Join key for the same player across periods. Synthetic IDs start at 90,000,000. |
| `season`, `season_type` | Observation season and competition. This builder uses regular seasons. |
| `target_season` | The next season in NBA year notation. |
| `is_synthetic` | True for every development row. False for every real row. |
| `observation_start_date` | First game date in the observation period. |
| `observation_date` | Last observation date, also the feature cutoff. |
| `target_start_date`, `target_end_date` | First and last dates of the later label period. |
| `target_offensive_rapm` | Later offensive impact. Higher means more points added per 100 eligible possessions. |
| `target_defensive_rapm` | Later defensive impact. Higher means more opponent points prevented per 100 eligible possessions. |

The real snapshot omits the two targets, target season and both target dates. It contains no speculative future values. Neither file includes player names. Keep IDs, seasons, dates, flags and labels outside the predictor matrix. Selecting every numeric column would accidentally include the player ID and potentially both outcomes.

**Example from the development data.** For the first cohort the builder uses synthetic statistics from October 20, 2016 through April 15, 2017. It attaches outcomes from October 20, 2017 through April 15, 2018. Changing those later outcomes cannot change the earlier statistics.

## All 47 predictors in export order

The authoritative tuple is `feature_engineering.FEATURE_COLUMNS`. The same list appears in each sidecar.

| Family | Columns |
|---|---|
| Age and workload (4) | `age`, `games_played`, `minutes`, `minutes_per_game` |
| Per 100 possessions (9) | `pts_per_100_possessions`, `ast_per_100_possessions`, `reb_per_100_possessions`, `oreb_per_100_possessions`, `dreb_per_100_possessions`, `stl_per_100_possessions`, `blk_per_100_possessions`, `tov_per_100_possessions`, `pf_per_100_possessions` |
| Per 36 minutes (6) | `pts_per_36`, `ast_per_36`, `reb_per_36`, `stl_per_36`, `blk_per_36`, `tov_per_36` |
| Shooting efficiency (5) | `fg_pct`, `fg3_pct`, `ft_pct`, `true_shooting_pct`, `effective_field_goal_pct` |
| League-relative efficiency (2) | `true_shooting_pct_above_league`, `effective_field_goal_pct_above_league` |
| Usage, playmaking and rebounding (6) | `usg_pct`, `ast_pct`, `ast_to_turnover`, `oreb_pct`, `dreb_pct`, `reb_pct` |
| Shot tracking (4) | `catch_shoot_fga_per_36`, `catch_shoot_efg_pct`, `pull_up_fga_per_36`, `pull_up_efg_pct` |
| Drives and passing (3) | `drives_per_36`, `passes_made_per_36`, `potential_ast_per_36` |
| Rim defense and rebounding (3) | `def_rim_fg_pct`, `reb_chances_per_36`, `reb_chance_pct` |
| Movement (2) | `dist_miles_per_36`, `avg_speed` |
| Hustle (3) | `deflections_per_36`, `contested_shots_per_36`, `screen_assists_per_36` |

### Reading the numbers

- `minutes` is the season total from traditional statistics. Per-36 rates divide counts by total minutes and multiply by 36. Per-100 rates use the advanced on-court possession count. The small reconstructed RAPM sample does not enter this calculation.
- Shooting fractions use makes divided by attempts. True shooting is `PTS / (2 × (FGA + 0.44 × FTA))`. Effective field goal percentage is `(FGM + 0.5 × FG3M) / FGA`. A value of 0.60 means 60%. Some efficiency measures can exceed 1.
- The league reference uses summed shooting components across all observation players before looking at the next roster. A relative value of +0.03 means three percentage points above the weighted league rate.
- `ast_to_turnover` divides assists by turnovers. `usg_pct`, `ast_pct` and the three rebound percentages use the observation season's advanced statistics. `def_rim_fg_pct` is the fraction made by opponents on tracked rim attempts. `reb_chance_pct` uses tracked rebounds divided by tracked chances.
- Tracking and hustle counts use their own measured minutes. The coverage of those feeds can be smaller than the traditional box-score coverage. The speed and distance feed supplies average speed and distance in miles.

## Historical data and time boundaries

The December 28, 2026 local audit found one NBA regular season. The 2024–25 schedule and 26,306 player-game records cover 1,230 games from October 22, 2024 through April 13, 2025. The snapshot contains 569 unique players, including 81 who played for multiple teams. Season aggregates count each player once. Six supplemental tables contain 569 players each. Rebounding covers 564 and hustle 567.

The only local Phase 2 ratings are for four games from October 22 through November 12, 2024. Those games yielded 672 eligible possessions and 71 players flagged `insufficient_data`. They overlap the observation period and provide no valid future labels. A single real pair for this snapshot needs 2025–26 regular-season possessions and matching descriptive Phase 2 outputs. A historical panel needs additional completed observation seasons and their respective following-season outputs.

The builder checks member files against their sidecars and reconciles game IDs, dates, games played, minutes and box totals with the observation schedule. Full-season aggregates cannot be sliced into a midseason observation. The dates describe when games happened. The cached files were retrieved later, so historical corrections made after a game cannot be reconstructed from them.

Real target loading checks the Phase 2 ratings hash, run mode, model version, season, schedule and referenced possession files. Both the target schedule and the label window must start after the observation cutoff. The loader reads existing exports and performs no fitting. It retains players with `standard` quality in the next period. Players without eligible later minutes are absent from the paired table. This creates selection bias toward returning players. Inspect `provenance.season_pairs` for unmatched counts and the number of eligible target games relative to the indexed schedule. A descriptive export alone does not guarantee full-season coverage.

## Missing values

| File | Missing predictor cells | Rows with at least one missing predictor | Missing targets |
|---|---:|---:|---:|
| Synthetic | 2,231 of 118,440 | 914 of 2,520 | 0 |
| Real snapshot | 196 of 26,743 | 69 of 569 | No target columns |

A measured zero is retained. A zero denominator leaves a ratio missing. For instance, 28 real players had no three-point attempts, 22 had no free throws and 19 had no turnovers. Missing tracking rows, unreported fields and unavailable or partial feeds also leave nulls. The sidecar's `missing_values` gives the count for each column. Any learned handling of these values belongs in your own pipeline.

## Rebuild and verify

```bash
python feature_builder.py --synthetic --seed 42
python feature_builder.py --season 2024-25
python -m pytest -q tests/test_phase3.py tests/test_feature_sources.py
```

`synthetic_data.py` uses only seeded random draws. It simulates nine fictional seasons with 360 players each, replacing 45 per season. The eight adjacent joins keep 315 returning players each, or 620 distinct fictional players across the paired file. The synthetic dates are fixed examples. Mock outcomes are simulated for each corresponding later period. They are not estimates derived from NBA possessions. Use the synthetic file only for development and never combine it with real rows.

`feature_engineering.py` computes the predictors using the Phase 1 preprocessing helpers. `feature_sources.py` validates the cached inputs. `feature_builder.py` pairs periods and exports the files. All three CLI modes run offline. Use `--data-dir` to select a different data root.

After verified 2025–26 Phase 2 files are available, run `python feature_builder.py --training-seasons 2024-25`. For several observation seasons, supply them together after `--training-seasons`. Each needs its own processed player statistics, normalized game logs and game index, plus the next season's non-smoke ratings CSV, model JSON, game index, referenced possession caches and metadata. Rebuilding replaces the output for the chosen mode. If a required input is missing, the command fails without substituting other data.

**Verification.** All 28 Phase 3 data checks passed. The full offline suite passed 135 tests and deselected three live tests. Checks cover calculations, date order, duplicate IDs, roster changes, missing values, corrupted or misdated sources, and repeatable exports. The real join path was exercised with temporary fixtures. The local NBA data remains unlabeled.
