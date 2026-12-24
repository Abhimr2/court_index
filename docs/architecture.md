# CourtIndex Phase 1 architecture

## Scope and design

Phase 1 is a reproducible, local-first NBA data pipeline. `nba_api` is the primary client for official NBA data. Collectors save provider-faithful raw tables; preprocessing produces canonical tables; validation gates downstream RAPM use. Network access is never required to rerun deterministic tests or process cached files.

The code stays as a small set of top-level modules so the complete path is easy to follow:

```text
NBA/static source -> collector -> raw file + metadata
                               -> preprocessing -> processed file + metadata
                               -> validation report / CLI status
```

`SCHEMA_VERSION` is `1.0.0`. Breaking column or semantic changes require a version increment. Generated `nba_api.expected_data` lists are advisory because live responses may add columns; collectors validate required subsets and preserve extra fields.

## Storage and filenames

The default root is `data/` and may be replaced with `--data-dir`.

- `data/raw/`: provider-faithful endpoint results and per-game inputs
- `data/processed/`: canonical snake_case tables and validated possessions
- `data/metadata/`: JSON sidecars and collection manifests

Paths are deterministic:

```text
data/<layer>/<dataset>/<season_slug>/<season_type_slug>/<dataset>[__<game_id>].<ext>
data/metadata/<dataset>/<season_slug>/<season_type_slug>/<dataset>[__<game_id>].metadata.json
```

Season-independent static datasets omit the season directories. Small static tables use CSV. Statistics, logs, play-by-play, box scores, and possessions use Parquet. A per-game file is the resumable unit for season possession collection; a manifest records completed, invalid, and failed games.

Raw and processed artifacts never reuse the same dataset name because metadata sidecars are keyed by dataset. The canonical processed outputs are `player-stats`, `player-team-stats`, and `normalized-game-logs`; the raw game-log dataset remains `game-logs`.

Atomic writes create a temporary sibling file, flush it, and replace the destination. A cache hit is allowed only when the data file exists, its metadata parses, `schema_version` matches, required columns exist, and metadata says the collection completed. `--refresh` bypasses the cache but does not delete the old valid file before a replacement is ready.

Required metadata fields are:

| Field | Meaning |
| --- | --- |
| `schema_version` | CourtIndex schema version |
| `dataset` | Stable dataset name |
| `source` | Endpoint or static source |
| `retrieved_at` | UTC ISO-8601 timestamp |
| `season` / `season_type` | Nullable source scope |
| `rows` / `columns` | Saved shape |
| `complete` | Whether the requested unit completed |
| `request` | Non-secret request parameters |
| `sha256` | Saved data-file digest |
| `notes` | Warnings, exclusions, or partial-state details |

## Types and column conventions

Raw files keep provider columns. Processed output uses lowercase `snake_case` and these logical types:

- IDs other than game IDs: nullable `Int64`
- `game_id`: pandas `string`, preserving leading zeroes
- counts: nullable `Int64` when integral; otherwise nullable `Float64`
- rates, percentages, minutes, and exposures: nullable `Float64`
- booleans: nullable `boolean`
- dates: `datetime64[ns]` for calendar dates and UTC timestamps for retrieval times
- text/categories: pandas `string`

Duplicate detection reports key collisions rather than silently discarding them. Functions return a new frame and do not mutate caller-owned frames.

## Canonical tables

### Players and teams

`players`: `player_id`, `full_name`, `first_name`, `last_name`, `is_active`.

`teams`: `team_id`, `full_name`, `abbreviation`, `nickname`, `city`, `state`, `year_founded`.

Player lookup is case-insensitive and whitespace-normalized. No match raises `LookupError`; multiple matches raise an ambiguity error instead of guessing.

### Traditional and advanced season statistics

The canonical identity key is `(season, season_type, player_id, team_id)`. Required shared columns are `season`, `season_type`, `player_id`, `player_name`, `team_id`, `team_abbreviation`, `age`, `games_played`, and `minutes`.

Traditional measures include wins/losses, field goals, threes, free throws, rebounds, assists, turnovers, steals, blocks, personal fouls, points, and plus-minus with their attempts and percentages.

Advanced measures include offensive/defensive/net rating, assist percentage and ratio, assist-to-turnover ratio, offensive/defensive/total rebound percentage, turnover ratio, effective field-goal percentage, true-shooting percentage, usage percentage, pace, possessions, and Player Impact Estimate when supplied.

`LeagueDashPlayerStats` can emit one whole-season row labelled with a player's final team plus `TEAM_COUNT > 1`, rather than a `TOT` row and team splits. Raw values and `team_count` must be retained. Team-specific splits come from game logs or explicit team-filtered collection; preprocessing never treats the final-team label as proof that all season production occurred for that team.

### Player game logs

The key is `(season, season_type, game_id, player_id, team_id)`. Required columns are `season`, `season_type`, `game_id`, `game_date`, `player_id`, `team_id`, `matchup`, minutes, and available traditional box-score measures. Dates are retained for chronological splits and all as-of features must filter source dates no later than the prediction date.

### Tracking and hustle

Tracking is supplementary and stored as separate named datasets because endpoint coverage and schemas vary. Supported names are mapped explicitly to an endpoint/measure type. An unavailable response produces a documented collection failure or empty result; it never blocks core traditional, advanced, or game-log collection. Pre-2013-14 tracking rows with all-zero attempts are unavailable data, not evidence of zero player activity. Hustle coverage before 2016-17 is treated as incomplete.

## RAPM-compatible possession schema

The canonical output is one row per reconstructed possession or possession segment. Required columns are:

```text
game_id, game_date, season, season_type, observation_id, observation_type,
possession_id, stint_id, period, offensive_team_id, defensive_team_id,
off_player_1, off_player_2, off_player_3, off_player_4, off_player_5,
def_player_1, def_player_2, def_player_3, def_player_4, def_player_5,
points, possessions, exposure_seconds, start_clock, end_clock,
home_offense, start_score_differential, end_score_differential,
start_event_number, end_event_number, source, valid, invalid_reason
```

Player slots are sorted by numeric ID for deterministic output; their order has no basketball meaning. `possessions` is `1.0` for a complete possession and may be `0.0` for a lineup exposure segment. `observation_id` is unique within a game. Invalid candidate rows may be retained with `valid=False`, a non-empty reason, and nullable player slots; only valid rows feed RAPM.

A valid row has two distinct teams, five unique positive player IDs per side, no player on both teams, non-negative points, non-negative exposure, and unique identifiers. Game-level validation compares reconstructed points to official totals and reports, rather than hides, any discrepancy.

## Possession reconstruction state machine

1. For 2019-20 and later, prefer the NBA live play-by-play feed because it includes explicit possession-team IDs and paired substitution-in/substitution-out events. Fall back to stats `PlayByPlayV3` for older games and documented live-feed failures.
2. Determine period-one starters from explicit starter data. Validate later periods, including overtime, with bounded `BoxScoreTraditionalV3` period-range requests and select the five largest positive minute values per team, rejecting ties or ambiguity. The state machine accepts whether that range describes the pre-substitution or post-substitution opening lineup only when explicit same-clock substitution events reconcile the two. Never treat every positive-minute row as a starter and never invent unknown players.
3. Sort live actions by `orderNumber`; preserve source order fields. Reset to validated period starters each period. Treat all substitutions at the same dead-ball clock as one atomic block, checking equal in/out counts and roster membership before applying it.
4. With the live feed, segment when the nonzero possession-team ID changes or the period ends. Attribute score using consecutive home/away score deltas, recording replay corrections as exceptions. With V3, use explicit event semantics rather than simple alternating-possession assumptions.
5. In the V3 fallback, a made field goal, true turnover, defensive rebound, live final free throw that transfers control, or period end can close a possession. Offensive rebounds continue it. Jump balls change control only when the event identifies the gaining team.
6. Technical, away-from-play, inbound, transition-take, and flagrant free throws do not automatically end possession. Multiple free throws form one sequence. Same-clock substitutions between attempts are preserved, scored, and explicitly excluded with `substitution_between_free_throws` until CourtIndex adopts and tests a foul-time RAPM attribution convention.
7. A lineup-changing substitution during a live possession splits the exposure/stint context. If source ordering cannot support an unambiguous ten-player lineup for scoring/control events, flag the observation.
8. Overtime is an additional period with a five-minute clock. Never assume regulation length when calculating duration.
9. Preserve event bounds, clocks, source name, and invalid reasons so reconstruction is auditable. Reconcile final play-by-play scoring with the official box score.

This design deliberately prefers excluded/flagged rows to fabricated lineups. Official endpoints do not guarantee enough information to repair every malformed game.

## Errors, retries, and pacing

- Invalid arguments and schemas raise `ValueError`.
- Missing or ambiguous lookups raise `LookupError` or a subclass.
- Exhausted provider/network operations raise a clear collection exception with the operation and attempt count.
- Empty but valid endpoint results return an empty frame with the provider schema and are recorded in metadata.
- Retries use bounded exponential backoff and request pacing; only transient failures are retried.
- Logs contain dataset/game context but never credentials or full sensitive headers.

## CLI contract

`main.py` accepts `--season`, `--season-type`, `--dataset`, `--game-id`, `--limit-games`, `--data-dir`, `--refresh`, `--validate-only`, `--timeout`, and `--log-level`. Dataset choices include `players`, `active-players`, `teams`, `traditional`, `advanced`, `game-logs`, supported tracking names, `possessions`, `processed`, and `all`.

`--game-id` is valid for per-game play-by-play/box-score/possession work. `--limit-games` limits season possession collection. `processed` transforms cached core sources without network access. `all` also materializes processed outputs. `--validate-only` reads all applicable cached artifacts and performs no network request or write. A non-zero exit status signals an argument, collection, persistence, or validation failure.

## Test gates

Deterministic tests cover static lookup, response parsing, retries, cache validity, atomic CSV/Parquet round trips, metadata, missing values, duplicates, merges, traded-player handling, chronological safety, substitutions, offensive rebounds, free throws, overtime, invalid lineups, and score reconciliation. Network tests are marked `live` and excluded from the default run.

Phase 2 readiness requires valid ten-player observations from representative completed games, scoring reconciliation with documented exceptions, and a successful default test run. Implemented code alone is not evidence of live-data completeness.
