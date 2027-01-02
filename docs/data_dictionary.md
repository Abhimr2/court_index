# Phase 6 data dictionary

Use [the integration guide](phase6_integration.md) for commands, [the model methodology](model_methodology.md) for estimators and [the rating methodology](rating_methodology.md) for the display scale.

## Keys, dates and provenance

- `player_id` is a positive integer. Use it across games, seasons and trades. Names and team abbreviations can change. `player_index` is a model-local zero-based offset. Never join tables on this offset.
- `game_id` is a ten-digit **string** for NBA games. Preserve leading zeroes. `season` uses `YYYY-YY`. Phase 6 uses `Regular Season`. Archive years are the **ending** year, so 2025 denotes 2024–25.
- `game_date`, feature cutoffs and rating dates are calendar days. A download timestamp records retrieval. Features include their cutoff day. Forecasts for a day precede every update from that day.
- `is_synthetic` is a Boolean. `dataset_provenance` is `real` or `synthetic` where present. Paths and manifests keep the two modes separate. Fictional IDs and schedules have no NBA interpretation.
- `sha256` identifies the bytes checked on load. A matching checksum detects changes relative to the manifest. It cannot prove the supplier recorded every play correctly.

## Historical sources

| Source | One row represents | Relevant fields and checks |
| --- | --- | --- |
| NBA Stats `league_game_finder` | Team in a game | `GAME_ID`, `TEAM_ID`, `GAME_DATE`, `PTS`. Both official team scores must reconcile. |
| `game_ids` | Scheduled game | `game_id`, `game_date`, `home_team_id`, `away_team_id`. Regular-season inclusion comes from the NBA schedule. |
| `normalized-game-logs` | Player appearance | Player, team, game, date, minutes, points and box totals. Team membership is checked for that game. |
| `player-stats` | Player-season aggregate | Traditional totals and advanced rates. Use one aggregate per traded player. Schedule, game logs, games played and available box totals must reconcile for a full-season snapshot. |
| NBA Stats tracking and hustle | Player-season within one feed | Catch-and-shoot, pull-up, drives, passing, defense, rebounding, speed and distance, hustle. Missing or unavailable feeds leave corresponding features null. |
| `phase6-pbp` | Ordered game event | `game_id`, `order_index`, `period`, `possession_number`, scores, `is_substitution`, `action_type`, `person_id`, `team_id`. |
| `phase6-possessions` | Archive possession candidate | Game, period, possession number, inclusive event bounds, offensive and defensive teams, ten player slots, `lineup_source`, `points`, `count_as_possession`. |

Play-by-play and possession archives come from [SportsDataverse hoopR NBA Stats data](https://github.com/sportsdataverse/hoopR-nba-stats-data), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Court Index retains the original Parquet files, restricts records to the official schedule, reconciles scores and event links, filters ambiguous possessions, renames fields and derives statistics. The two archive tables share a provider. NBA Stats team totals and player logs supply separate checks. Passing those checks does not independently certify all ten players on the floor at every instant.

## Prepared season tables

By default, `data/processed/phase6/<scope>/<season>/` contains the following files. `coverage.json` one directory above summarizes the run. A partial update can contribute verified possessions without a completed season's features or targets.

| File | Grain | Contents |
| --- | --- | --- |
| `audit.json` | One season | Dates, source checksums, coverage and exclusions. Completed seasons add RAPM fit details, snapshot counts and null counts by feature. |
| `possessions.parquet` | One eligible possession | Unique game and possession key. `observation_id` identifies the model row. `offensive_team_id`, `defensive_team_id`, `off_player_1` through `off_player_5`, and `def_player_1` through `def_player_5` specify the matchup. `points` is the observed score, `possessions` the exposure. |
| `logs.parquet` | One real player-game | `player_id`, `player_name`, `team_abbreviation`, `game_id`, `game_date`, `min`. Used for roster history and dated exposure summaries. |
| `features.parquet` | One completed player-season | Identity, provenance, `observation_start_date`, `observation_date` and the 47 predictors below. |
| `labels.parquet` | One player in the seasonal RAPM design | `offensive_rapm`, `defensive_rapm`, `offensive_possessions`, `defensive_possessions`, `label_offensive_variance`, `label_defensive_variance`. Estimates are in points per 100 possessions. Sampling variances use squared units. |

`scheduled_games`, `score_verified_games` and `eligible_games` count successively stricter stages. `rejected_games` groups entire game IDs by reason. A game can fail more than one check. `exclusion_counts` assigns the first applicable rejection reason to each excluded row, including noncounting plays and substitutions during live action. `eligible_players` counts unique players in accepted lineups, which can differ from the number of players with NBA season totals. Never sum seasonal unique counts to estimate unique players across seasons.

The possession table retains Phase 1 compatibility fields. `start_event_number` and `end_event_number` refer to archive event order within a game. `lineup_source` identifies the archive's lineup method. Optional clock, stint or exposure fields can be missing when the source does not supply a compatible value. Never replace an unknown player or points total to make a row pass.

## Ordered player features

`feature_engineering.FEATURE_COLUMNS` is the executable allowlist. The following groups follow its order. Scale per-100 counts by the player's season possession total, per-36 counts by minutes in the corresponding source and percentages as fractions. `0.03` above league means three percentage points. Zero attempts or zero exposure produce missing rates.

```text
age, games_played, minutes, minutes_per_game
pts_per_100_possessions, ast_per_100_possessions, reb_per_100_possessions,
oreb_per_100_possessions, dreb_per_100_possessions, stl_per_100_possessions,
blk_per_100_possessions, tov_per_100_possessions, pf_per_100_possessions
pts_per_36, ast_per_36, reb_per_36, stl_per_36, blk_per_36, tov_per_36
fg_pct, fg3_pct, ft_pct, true_shooting_pct, effective_field_goal_pct,
true_shooting_pct_above_league, effective_field_goal_pct_above_league
usg_pct, ast_pct, ast_to_turnover, oreb_pct, dreb_pct, reb_pct
catch_shoot_fga_per_36, catch_shoot_efg_pct, pull_up_fga_per_36, pull_up_efg_pct,
drives_per_36, passes_made_per_36, potential_ast_per_36, def_rim_fg_pct,
reb_chances_per_36, reb_chance_pct, dist_miles_per_36, avg_speed,
deflections_per_36, contested_shots_per_36, screen_assists_per_36
```

True shooting uses `PTS / (2 × (FGA + 0.44 × FTA))`. Effective field goal percentage uses `(FGM + 0.5 × FG3M) / FGA`. League rates use the summed components across the observation roster before matching next-season labels. Exposure and tracking feeds can have different coverage. `def_rim_fg_pct` measures opponents' makes divided by attempts at the rim.

## Model files and evaluation

Each statistical forecast directory is keyed by its **target** season.

| Artifact | Interpretation |
| --- | --- |
| `development.parquet` | One matched player and observation season. Adds `target_season`, `target_start_date`, `target_end_date`, `target_offensive_rapm` and `target_defensive_rapm` to the snapshot. Includes historical training and validation rows. |
| `offense_model.joblib`, `defense_model.joblib` | Selected fitted pipelines. `candidates/<family>/` retains each family's two pipelines. Load only trusted local artifacts. |
| `metadata.json` | Ordered features, training and validation dates, candidate scores, parameters, model and dataset hashes, software versions, forecast scope and prior calibration method. |
| `priors.parquet` | One forecast per observation-roster player, including players who never qualify for the target evaluation. `predicted_offensive_rapm`, `predicted_defensive_rapm` and `predicted_total_rapm` are forward-looking estimates. |
| `player_errors.parquet` | Scorable players only. Contains forecasts, realized RAPM labels, exposures, dates and family predictions. Subtract the forecast from the label to compute a signed residual. |
| `statistical_report.json` | Per-forecast selection, errors and subgroups plus pooled historical development results. Final test errors are separate. |

In the scoring evaluation, named model columns are rates in points per 100 possessions. A corresponding `<model>_variance` is an observed-outcome prediction variance in squared rate units. The model input excludes the outcome. `prior_minutes` and `prior_possessions` describe earlier exposure for grouping. `pooled`, `by_season`, `by_window`, `by_minutes` and `by_exposure` report possession metrics. `lineup_offense`, `lineup_defense`, `lineup_net` and `team_game` use different aggregation levels. Undefined statistics are JSON nulls.

## Rating export

`ratings.parquet` and `ratings_export.csv` carry one player per `rating_date`. Use `player_id`, `player_name`, `team`, `season`, `games_played` and `minutes_played` for context. Check `sample_quality` and `is_provisional` before ranking.

- `offensive_rapm`, `defensive_rapm`, `total_rapm` measure impact in points per 100 possessions. `total_std` measures uncertainty on that same scale.
- `offensive_rating`, `defensive_rating`, `overall_rating` are integers from 40 through 99. `offensive_rank`, `defensive_rank`, `overall_rank` use unrounded impact. Provisional ranks are missing.
- `rating_lower_bound`, `rating_upper_bound`, `rating_interval_width` are in displayed rating units. They describe uncertainty about total impact.
- `reference_id` joins the export to `reference.json` and `distribution.json`. `rating_scale_version` identifies the mapping. Check both when comparing dates.
