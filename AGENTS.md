# CourtIndex Phase 1 agent contract

Phase 1 covers NBA data collection, local storage, preprocessing, and validation only. Do not add ratings, RAPM fitting, machine learning, an API, or a frontend.

## Ownership

- Lead: `main.py`, `README.md`, `AGENTS.md`, `docs/architecture.md`
- Data research: `docs/data_sources.md`
- Player collection: `data_collection.py`
- Lineup/possession collection: `lineup_collection.py`
- Infrastructure: `utils.py`, `requirements.txt`, `.gitignore`
- Preprocessing: `preprocessing.py`
- Independent review: `tests/`, `docs/validation_report.md`

Only the owner edits a file while parallel work is active. Coordinate shared-interface changes with the lead first.

## Required conventions

- Support seasons in NBA form (`YYYY-YY`) and at least `Regular Season` and `Playoffs`.
- Preserve provider column names and values in raw files. Processed tables use lowercase `snake_case` names.
- Join on stable IDs, never names. Keep NBA IDs as nullable integer values in tabular data and game IDs as zero-padded strings.
- Use timezone-aware UTC retrieval timestamps and ISO-8601 dates in metadata.
- Do not replace missing values with zero unless zero is semantically proven.
- Do not mix a traded player's aggregate row with team-specific rows in an aggregation.
- Do not use full-season values as if they were known earlier in that season.
- Never invent a player or lineup. Retain or report invalid observations with a reason, and exclude them from valid RAPM output.
- All network functions accept a timeout indirectly through `RequestConfig`; collection functions accept `season`, `season_type`, `refresh`, and `data_dir` where relevant.
- Bounded retries apply only to transient failures (timeouts, connection failures, HTTP 429, and HTTP 5xx). Do not retry permanent 4xx responses.
- Cache writes are atomic. Raw and processed data are separate. Every persisted dataset has a JSON metadata sidecar.
- Deterministic tests use mocks and local fixtures. Tests that contact NBA services are explicitly marked `live` and run separately.

## Public interfaces

Infrastructure (`utils.py`):

- `RequestConfig(timeout=30.0, max_retries=3, backoff_factor=1.0, min_interval=0.6)`
- `request_with_retry(operation, *, config, operation_name)`
- `dataset_path(data_dir, layer, dataset, *, season=None, season_type=None, game_id=None, extension=None)`
- `save_dataframe(frame, path)` / `load_dataframe(path)` for CSV and Parquet
- `write_metadata(path, metadata)` / `read_metadata(path)`
- `save_dataset(frame, path, *, metadata)` / `load_cached_dataset(path, *, required_columns=None)`
- `build_metadata(...)` and `validate_metadata(...)`

Player collection (`data_collection.py`):

- `get_all_players()`, `get_active_players()`, `get_teams()`
- `find_player_id(name, *, active_only=False)`
- `collect_traditional_stats(season, season_type="Regular Season", ...)`
- `collect_advanced_stats(season, season_type="Regular Season", ...)`
- `collect_player_game_logs(season, season_type="Regular Season", ...)`
- `collect_tracking_stats(season, dataset, season_type="Regular Season", ...)`

Lineup collection (`lineup_collection.py`):

- `collect_game_ids(season, season_type="Regular Season", ...)`
- `collect_play_by_play(game_id, *, season, season_type=..., ...)`, `collect_box_score(game_id, *, season, season_type=..., ...)`
- `reconstruct_possessions(play_by_play, box_score, *, game_id, season, season_type, game_date=None)`
- `collect_game_possessions(game_id, *, season, season_type, ...)`
- `collect_season_possessions(season, season_type="Regular Season", *, limit_games=None, ...)`
- `validate_possessions(frame, *, valid_player_ids=None)`

Preprocessing (`preprocessing.py`):

- `standardize_columns`, `normalize_dtypes`, `duplicate_rows`, `missing_value_report`
- `merge_player_stats`, `combine_seasons`, `resolve_traded_player_rows`
- `add_league_relative_shooting`, `add_possession_adjusted_stats`
- `validate_lineup_observations`

See `docs/architecture.md` for schemas, filenames, error behavior, and the possession state machine.
