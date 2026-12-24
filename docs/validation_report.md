# CourtIndex Phase 1 validation report

Review date: 2026-12-23  
Reviewer: independent testing agent  
Status: **implementation complete; sample live validation passed; full-season possession acquisition not yet run**

This report distinguishes deterministic mocked testing, live endpoint evidence,
and full-season collection. A passing mocked test does not prove provider
availability, and a successful live sample does not prove every historical game
can be reconstructed.

## Conclusion

The Phase 1 pipeline is implemented and independently tested. Core 2024-25
player tables, all eight supplementary tracking/hustle tables, three processed
player datasets, and four possession games were collected through the production
cache/metadata layer. All four games reconcile exactly to official final scores,
including an overtime game. Every observation admitted
as valid has two disjoint five-player lineups and unique identifiers.

CourtIndex is ready to begin **Phase 2 method prototyping on `valid=True` rows**.
It is not yet ready for full-season RAPM training: season-wide possession
collection has intentionally not been run, and same-clock substitutions between
free throws remain conservatively excluded and documented.

## Agent workflow and contributions

Native subagents were used. Research, possession-method investigation, and
infrastructure audit ran concurrently during Stage A. Player collection,
lineup/PBP collection, and infrastructure implementation then ran in parallel
under exclusive file ownership. Preprocessing and independent review began as
slots became available; the lead integrated the CLI, repaired cross-module
defects, ran live collection, and performed final verification.

| Role | Contribution |
| --- | --- |
| Lead architect/orchestrator | Repository assessment, shared contracts/schemas, `main.py`, architecture, README, integration, live validation, final fixes |
| NBA data research / player statistics | Endpoint and historical-coverage research, `docs/data_sources.md`, `data_collection.py` |
| Lineup and possession research | Live/V3 methodology, starter/substitution findings, initial game/PBP/box collection layer |
| Infrastructure and storage | `utils.py`, atomic persistence, metadata/hash validation, caching, retries/pacing, dependencies, ignore policy |
| Preprocessing and data quality | `preprocessing.py`, dtype/merge/trade/efficiency/as-of/lineup transformations |
| Independent testing and review | Deterministic/live tests, adversarial defect reproduction, this validation report |

The first possession implementation delivery was incomplete; independent review
blocked the gate, and the lead completed and repaired the state machine before
any live success was claimed. Agents did not edit the same owned source files
simultaneously. No changes were pushed to GitHub.

## Executed tests

### Deterministic default suite

Command:

```bash
.venv/bin/python -m pytest -q
```

Actual result:

```text
64 passed, 3 deselected in 0.57s
```

The three deselected tests are explicitly marked `live`. The default suite uses
temporary directories, mocked endpoints, and synthetic frames; it performs no
network requests.

Coverage includes:

- season/type/game-ID validation and deterministic paths;
- atomic CSV/Parquet writes, metadata hashes, request redaction, cache reuse,
  incomplete/tampered cache rejection, and failed-write cleanup;
- bounded retry, exponential backoff, `Retry-After`, permanent HTTP failures,
  and retry exhaustion;
- exact, missing, and ambiguous player lookup;
- required-subset response validation, refresh behavior, timeout propagation,
  zero-padded game-log IDs, and every tracking/hustle mapping;
- game-ID deduplication, Live PBP preference, Stats V3 fallback, and box-score
  parsing;
- valid/invalid ten-player observations, duplicate IDs, player overlap, unknown
  IDs, score mismatch, offensive rebounds, technical free throws, atomic
  substitutions, same-clock free-throw substitutions, period transitions,
  overtime starters, resumable manifests, and historical V3 invalidation;
- missing values, duplicate reporting, one-to-one merges, season combination,
  traded-player aggregate safety and team splits, chronological as-of filtering,
  weighted league shooting baselines, possession denominators, and lineup checks;
- CLI collection, cache-only validation, argument errors, and materialization of
  processed outputs from `--dataset all`.

### Opt-in live suite

Command:

```bash
.venv/bin/python -m pytest -m live -q
```

Actual result:

```text
3 passed, 64 deselected in 10.99s
```

These tests contacted NBA services for the completed 2024-25 core tables and
games `0022400001` and `0022400071`. Live tests remain separate because service
availability is outside the repository's control.

## Live dataset evidence

### Core and supplementary raw data

| Dataset | Dimensions | Completeness evidence |
| --- | ---: | --- |
| Traditional totals | 569 x 69 | Completed 2024-25 table |
| Advanced totals | 569 x 79 | Completed 2024-25 table |
| Player game logs | 26,306 x 72 | Completed 2024-25 table |
| Historical player directory | 5,198 x 5 | Installed static snapshot |
| Active player directory | 519 x 5 | Current installed snapshot, not historical |
| Team directory | 30 x 7 | Current installed snapshot |
| Catch-and-shoot | 569 x 16 | Positive attempt denominator observed |
| Pull-up shooting | 569 x 16 | Positive attempt denominator observed |
| Drives | 569 x 25 | Positive drive count observed |
| Passing | 569 x 18 | Positive pass count observed |
| Defense | 569 x 14 | Positive defended-attempt denominator observed |
| Rebounding | 564 x 35 | Positive rebound-opportunity denominator observed |
| Speed/distance | 569 x 15 | Positive distance observed |
| Hustle | 567 x 28 | Positive games/measure signal observed |

Each persisted table has a JSON sidecar containing source, non-secret request
parameters, UTC retrieval time, dimensions, schema version, completeness, notes,
and SHA-256.

### Processed player data

| Dataset | Dimensions | Independent checks |
| --- | ---: | --- |
| Player-season stats | 569 x 152 | No duplicate player-season keys |
| Player-team stats | 654 x 135 | No duplicate player/team keys |
| Normalized game logs (`normalized-game-logs`) | 26,306 x 73 | No duplicate keys or missing dates |

There are 81 multi-team player-season rows. All 81 have the misleading final-team
ID cleared in aggregate output. Their game-log-derived team splits contain no
duplicate keys, and summed points, makes, attempts, rebounds, assists, turnovers,
steals, and blocks reconcile exactly to the corresponding season totals.

Game-log dates span 2024-10-22 through 2025-04-13 and game IDs remain strings.
League-relative shooting and per-100-possession fields were generated only where
their required denominators exist.

## Live possession validation

| Game | Context | Rows | Valid | Explicitly excluded | Score reconciliation |
| --- | --- | ---: | ---: | ---: | --- |
| `0022400001` | Regulation; substitutions between free throws | 224 | 212 | 12 | ATL 117, BOS 116 — exact |
| `0022400061` | Regulation; malformed duplicate substitution-out evidence | 199 | 178 | 21 | BOS 132, NYK 109 — exact |
| `0022400062` | Regulation; substitutions between free throws | 216 | 204 | 12 | LAL 110, MIN 103 — exact |
| `0022400071` | Overtime; unusual period-entry substitutions | 272 | 238 | 34 | PHX 116, LAC 113 — exact |

The season-wide game index contains 1,230 unique 2024-25 regular-season games.
A resumable CLI sample collected games `0022400061` and `0022400062` into a
415-row aggregate with 382 valid rows; this is a limited sample, not a full-season
possession corpus.

For the overtime game, period 5 has 21 valid rows out of 29. After repairing the
period-entry state transition, no membership, lineup-size, or propagation errors
remain and `game_errors` is empty. Across all four explicit games:

- every valid row has five unique offensive and five unique defensive player IDs;
- valid offensive and defensive lineups are disjoint;
- observation IDs are unique within games;
- reconstructed points exactly match official team totals;
- every invalid row has a concrete source/attribution reason.

The 62 free-throw rows are excluded deliberately because foul-time RAPM attribution
can differ from clock-exposure attribution when a substitution occurs between
attempts. The raw event bounds and clocks are preserved for a future explicit
policy; the implementation does not guess. Game `0022400061` also contains a
source-level anomaly: Al Horford is recorded as substituting out twice in the
fourth quarter without an intervening substitution-in event. Six observations
carry the immediate substitution error and 11 subsequent observations carry the
resulting unknown lineup state. Those 17 rows are explicitly invalid rather than
silently repaired.

## Defects found and resolved

Independent review found the following material defects before the final run:

1. The first lineup module delivery lacked all four reconstruction/validation
   public functions, making `main.py` unimportable. The functions were appended
   and covered by completion-gate tests.
2. Period-starter evidence was initially reset after start-clock substitutions,
   undoing real overtime changes and corrupting later lineups. A minimal synthetic
   reproducer and live game `0022400071` identified the event-order bug. The
   state transition now supports validated pre-substitution period starters and
   applies start-clock substitutions without resetting them.
3. Outer player-stat merges treated one-sided nulls on unmatched rows as
   conflicts, leaving compatible identity fields unnecessarily duplicated. The
   comparison now checks only rows where both sources supplied a value and then
   coalesces.
4. `--dataset all` initially collected raw tables without materializing
   preprocessing. It now writes player-season, player-team, and normalized
   game-log Parquet datasets; `--dataset processed` also supports cached raw input.
5. Single-game PBP/box functions advertised optional season scope even though
   deterministic paths required it. `season` is now an explicit required keyword.
6. Season possession manifests initially missed the `write_metadata` import. The
   import and a deterministic manifest test were added.

All regression tests for these defects pass in the final deterministic suite.

## Remaining limitations

- Full-season possession collection was not run. The implementation is resumable,
  but broader score/lineup reconciliation is required before full model training.
- Same-clock substitutions between free throws are retained as explicit invalid
  rows until CourtIndex chooses and documents foul-time versus clock-time RAPM
  attribution.
- NBA Live PBP is a recent-season source. Historical Stats V3 events lacking
  explicit possession/substitution evidence are collected but returned as
  unsupported/invalid rather than guessed.
- Period starter validation relies on bounded Stats V3 range queries. Provider
  outages or ambiguous fifth-player minutes cause explicit invalidation.
- Static active-player and franchise attributes are current snapshots, not
  historical rosters or names.
- Tracking is supplementary: meaningful coverage begins later than core box-score
  history, and nonempty rows alone do not prove availability.
- NBA interfaces are unversioned and can change. Request pacing, caching, bounded
  retries, raw preservation, and required-subset schema validation reduce but do
  not eliminate that risk.
- NBA.com terms limit some statistical/play-by-play uses. Commercial deployment
  requires legal and licensing review.

## Completion gates

| Gate | Status | Evidence |
| --- | --- | --- |
| 1 — Architecture | Complete | Repository assessment, frozen contracts, architecture and source research |
| 2 — Collection | Complete in code; live sample verified | Core/auxiliary tables plus four possession games |
| 3 — Data quality | Complete in code; sample verified | Processed datasets, traded-player reconciliation, leakage and lineup tests |
| 4 — Reliability | Complete | Atomic cache, hashes, metadata, retry/pacing, per-game resume/manifest |
| 5 — Testing | Complete for implemented scope | 64 deterministic and 3 live tests passed |
| 6 — Phase 2 readiness | Conditional | Safe for valid-row prototyping; full-season RAPM training awaits broader collection |

The decisive distinction is between **pipeline readiness** and **training-data
completeness**: the pipeline has passed Phase 1 implementation and sample gates,
while the full-season possession corpus remains future execution work.
