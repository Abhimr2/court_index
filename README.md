# CourtIndex

CourtIndex estimates NBA player impact from reconstructed possessions. Phase 1 collects and validates the data. Phase 2 fits offensive and defensive regularized adjusted plus-minus (RAPM), evaluates it on later games, and converts total impact to a provisional 40–99 rating.

**Current evidence is limited to a four-game smoke test.** Every player in that export has insufficient data. The [validation report](docs/phase2_validation_report.md) gives the measured coverage and baseline comparisons.

## What Phase 1 collects

- Historical/current player and current-franchise reference data
- Traditional and advanced season statistics
- Player game logs
- Supplementary tracking and hustle measures
- Game IDs, play-by-play, and box scores
- Auditable, ten-player possession observations for RAPM

The official NBA Stats interfaces accessed through `nba_api` are the primary source. Recent games can use the NBA Live feed for its explicit possession and substitution fields; Stats V3 is the historical fallback. Source provenance and collection completeness are saved with every dataset.

## Setup

Use Python 3.12 or newer for the pinned scientific packages. The local test run used Python 3.14.6. Update the existing environment with

```bash
.venv/bin/python -m pip install -r requirements.txt
```

For a new environment, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

NBA endpoints can be slow or temporarily unavailable. CourtIndex paces uncached requests, uses bounded retries for transient failures, and reuses validated local caches. It does not bypass provider controls.

## Train from the local cache

From the repository root, activate the environment and train offline.

```bash
source .venv/bin/activate
python train.py --season 2024-25
```

The CLI prints a JSON summary with coverage, exclusions, selected penalty, held-out metrics and output paths. A normal run writes the following files under the selected data root.

| File | Contents |
|---|---|
| `processed/player-ratings/2024_25/regular_season/player-ratings.csv` | Descriptive season estimates, player names, possession counts, quality flags and ranks |
| `metadata/player-ratings/2024_25/regular_season/player-ratings.metadata.json` | Phase 1 sidecar with dimensions, scope and CSV hash |
| `metadata/rapm-model/2024_25/regular_season/rapm-model.json` | Held-out and descriptive fits, data provenance, evaluation, rating anchors and software versions |

With fewer than 30 eligible games, 3,000 eligible observations or three distinct dates, the CLI automatically adds `-smoke` to both dataset names and filenames and flags every estimate as `insufficient_data`. These cutoffs are display safeguards. Clearing them does not establish reliability. Fewer than three dates also skips held-out evaluation. A flat validation search uses a documented fallback of 1,000.

```bash
python train.py --help
python train.py --season 2024-25 --alpha 1000
python train.py --season 2024-25 --data-dir data
python train.py --season 2024-25 --smoke-test
python -m pytest -q
```

Use `--alpha` to fix the penalty, `--data-dir` to change both input and output roots, and `--smoke-test` to force separate diagnostic files. Each run replaces the previous artifacts for the same scope and mode. See the [code walkthrough](docs/phase2_walkthrough.md) for a real possession and model reload example, and the [Phase 2 architecture](docs/phase2_architecture.md) for mathematical and data contracts.

## Collect Phase 1 data

To resume the full season when ready for a lengthy network job, run the following command without `--refresh`. The collector reuses validated per-game caches. Rerun training after collection.

```bash
python main.py --season 2024-25 --dataset possessions
```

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

Full-season model validation remains open. Inspect game coverage, excluded possessions, unseen players, rating changes and both prediction baselines before drawing conclusions.
