# CourtIndex

CourtIndex is a transparent, reproducible NBA player-impact project. This repository currently implements Phase 1 only: data collection, storage, preprocessing, possession/lineup reconstruction, and validation. It does **not** calculate RAPM or player ratings yet.

## What Phase 1 collects

- Historical/current player and current-franchise reference data
- Traditional and advanced season statistics
- Player game logs
- Supplementary tracking and hustle measures
- Game IDs, play-by-play, and box scores
- Auditable, ten-player possession observations for future RAPM work

The official NBA Stats interfaces accessed through `nba_api` are the primary source. Recent games can use the NBA Live feed for its explicit possession and substitution fields; Stats V3 is the historical fallback. Source provenance and collection completeness are saved with every dataset.

## Setup

Python 3.11 or newer is recommended. The existing project environment can be updated with:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

To build a new environment instead:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

NBA endpoints can be slow or temporarily unavailable. CourtIndex paces uncached requests, uses bounded retries for transient failures, and reuses validated local caches. It does not bypass provider controls.

## CLI

The completed 2024-25 season is the default development target. Examples:

```bash
.venv/bin/python main.py --season 2024-25 --dataset players
.venv/bin/python main.py --season 2024-25 --dataset teams
.venv/bin/python main.py --season 2024-25 --dataset traditional
.venv/bin/python main.py --season 2024-25 --dataset advanced
.venv/bin/python main.py --season 2024-25 --dataset game-logs
.venv/bin/python main.py --season 2024-25 --dataset possessions --limit-games 5
.venv/bin/python main.py --season 2024-25 --dataset possessions --game-id 0022400061
.venv/bin/python main.py --season 2024-25 --dataset processed
.venv/bin/python main.py --season 2024-25 --dataset all --limit-games 5
```

Use `--season-type Playoffs` for postseason data, `--refresh` to bypass a valid cache, and `--data-dir PATH` to choose another storage root. `--dataset processed` transforms already-cached traditional, advanced, and game-log data without a network request. `--validate-only` reads existing artifacts without contacting NBA services. `--timeout`, `--max-retries`, `--pace`, and `--log-level` control reliability and diagnostics. Run `python main.py --help` for the implemented dataset names and all options.

Tracking datasets are collected explicitly because their coverage is narrower:

```bash
.venv/bin/python main.py --season 2024-25 --dataset catch-shoot
.venv/bin/python main.py --season 2024-25 --dataset passing
.venv/bin/python main.py --season 2024-25 --dataset hustle
```

## Data layout

```text
data/
├── raw/          # provider-faithful endpoint tables and per-game inputs
├── processed/    # canonical snake_case tables and validated possessions
└── metadata/     # provenance, hashes, completeness, manifests, warnings
```

Small static tables use CSV. Larger statistics, logs, play-by-play, box-score, and possession tables use Parquet. Processed player outputs are named `player-stats`, `player-team-stats`, and `normalized-game-logs`, so their metadata cannot collide with raw sources. Writes are atomic. Per-game files make a season collection resumable without re-downloading successful games.

Raw data is never overwritten by preprocessing. Metadata records the source, retrieval time, season, season type, schema version, request parameters, dimensions, completeness, content hash, and notes. Generated data is intentionally ignored by Git.

## Data-quality rules

- IDs, not names, are used for joins.
- Game IDs remain strings so leading zeroes are preserved.
- Missing values are reported and are not automatically changed to zero.
- Traded players' whole-season totals are not mixed with team-specific records.
- Dates are retained for chronological splits; full-season values must not leak into earlier predictions.
- A valid RAPM observation contains five unique offensive players, five unique defensive players, disjoint lineups, valid team/player IDs, and a unique within-game identifier.
- Ambiguous or incomplete lineup evidence is flagged with an explicit reason rather than guessed.
- Reconstructed scoring is checked against official game totals.

See [the architecture](docs/architecture.md), [verified data sources](docs/data_sources.md), and [the validation report](docs/validation_report.md) for full schemas, evidence, and limitations.

## Tests

Deterministic tests use mocks and local fixtures:

```bash
.venv/bin/python -m pytest -m "not live"
```

Opt-in live checks contact external NBA services and are kept separate:

```bash
.venv/bin/python -m pytest -m live
```

The default test run must never require network access. A passing mocked suite proves parser, storage, transformation, and validation behavior; it is not evidence that every NBA endpoint or historical game is currently available.

## Known source limitations

- NBA Stats is not a versioned, guaranteed public API. Schemas and availability can change.
- Static `is_active` reflects the present, not historical season rosters.
- Meaningful player tracking begins around 2013-14; hustle coverage is considered complete only from 2016-17.
- The NBA Live play-by-play feed is useful for recent seasons but is not a 10-15-season source.
- Historical Stats V3 play-by-play lacks some explicit substitution and possession fields, so invalid observations may be excluded.
- Full-season possession collection is request-heavy. Validate a small representative sample before expanding.
- NBA.com terms restrict some uses of statistics and play-by-play. Commercial deployment requires legal/licensing review.

Phase 2 should begin only after the validation report demonstrates RAPM-compatible possessions on representative completed games with documented exceptions.
