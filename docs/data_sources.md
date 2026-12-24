# CourtIndex data sources

Research and live checks were performed with `nba_api==1.12.0` on
2026-12-23. Availability is an observation, not an NBA service-level
guarantee. NBA Stats is not a versioned public API, so collectors validate a
required subset of columns and preserve extra source columns.

## Recommended sources

| Need | Primary | Fallback or check | Decision |
| --- | --- | --- | --- |
| Player/team IDs | `nba_api.stats.static` | IDs in game data | Offline and fast, but `is_active` and current team names are not historical facts. |
| Season totals | `LeagueDashPlayerStats` | Team splits from game logs | Use Base and Advanced; retain `TEAM_COUNT`. |
| Player games | `PlayerGameLogs` | Per-game box scores | Preserve dates for chronological validation. |
| Game IDs | `LeagueGameFinder` | Schedule/live feeds | Dedupe `GAME_ID`; output normally has one row per team/game. |
| Recent PBP | NBA Live through `nba_api.live` | Stats `PlayByPlayV3` | Live has possession-team and ordered-action fields, but limited history. |
| Historical PBP | Stats `PlayByPlayV3` | `pbpstats` validation | A sampled 2010-11 game worked; event order still needs validation. |
| Box scores | Provider-matched Live or `BoxScoreTraditionalV3` | Alternate provider | Record both sources when cross-checking; never silently mix semantics. |
| Tracking | `LeagueDashPtStats` | None required | Supplementary; absence does not block the core pipeline. |
| Hustle | `LeagueHustleStatsPlayer` | None required | Supplementary; incomplete before 2016-17. |
| Possession parser | CourtIndex state machine | `pbpstats` | Keep `pbpstats` optional as an independent validator. |

Basketball Reference and unversioned third-party files are useful for manual
reasonableness checks, but not automatic fallbacks: they do not preserve the
same stable IDs, event semantics, or provenance. Commercial use should rely
on an appropriately licensed provider.

## Verified compatibility

The live probes used the completed 2024-25 regular season. Small date probes
used 2024-10-22 and game-level probes used `0022400061`.

| Interface | Observed result | Required/core fields |
| --- | ---: | --- |
| Static players | 5,198 historical; 519 marked active | ID, name fields, active flag |
| Static teams | 30 current teams | ID, names, abbreviation, location, founding year |
| `LeagueDashPlayerStats` | Base 569 x 69; Advanced 569 x 79 | player/team identity, age, GP, minutes, requested measures |
| `PlayerGameLogs` | 42 x 72 for opening day | season, player/team/game IDs, date, matchup, box score |
| `LeagueGameFinder` | 4 x 28 for two games | game ID/date and team ID |
| `PlayByPlayV3` | 402 x 24 plus video table | order, period, clock, IDs, event semantics, score |
| `BoxScoreTraditionalV3` | 25 player, 4 starter/bench, 2 team rows | IDs, position, minutes, points, home/away IDs |
| `LeagueDashPtStats` | 564-569 rows by measure | IDs and measure-specific denominators |
| `LeagueHustleStatsPlayer` | 567 x 28 | IDs, games, minutes, hustle measures |

Generated `expected_data` declarations lag live results. Observed additions
included `NICKNAME`, fantasy fields, `TEAM_COUNT`, and PBP `shotValue`.
Collectors therefore require a stable subset and preserve every extra column.

Traditional totals include the player/team identity fields, age, games,
wins/losses, minutes, shooting, rebounds, assists, turnovers, steals, blocks,
fouls, points, plus-minus, and `TEAM_COUNT`. League-wide collection returns
one row per player. For a traded player it can contain whole-season totals
while the team fields identify the final team and `TEAM_COUNT > 1`; that is
not a team split. Derive team-specific records from dated game logs or
explicit team-filtered calls.

Advanced totals include offensive/defensive/net rating, assist percentage,
assist-to-turnover and assist ratios, rebound percentages, turnover ratio,
effective field-goal percentage, true-shooting percentage, usage, pace,
possessions, and PIE. Estimated/provider-specific variants remain raw and
must not be treated as interchangeable.

Game-log identity is `(SEASON_YEAR, GAME_ID, PLAYER_ID, TEAM_ID)`. Read
`GAME_ID` as text to preserve zeroes and retain `GAME_DATE` for chronological
splits. Stats V3 PBP supplies action order, period, clock, actor IDs,
action/subtype, descriptions, and running scores. Sampled Live actions also
provided `orderNumber`, `possession`, `timeActual`, and related participant
IDs. Live box scores expose a starter flag; V3 exposes player position. Lineup
code must still validate exactly five starters.

## Tracking map and coverage

| Dataset | Measure/source | Representative data |
| --- | --- | --- |
| `catch-shoot` | `CatchShoot` | attempts, makes, points, percentages |
| `pull-up` | `PullUpShot` | attempts, makes, points, percentages |
| `drives` | `Drives` | drives, points, passes, assists, turnovers, fouls |
| `passing` | `Passing` | passes and secondary/free-throw/potential assists |
| `defense` | `Defense` | steals, blocks, rebounds, defended rim attempts |
| `rebounding` | `Rebounding` | contested rebounds and opportunities |
| `speed-distance` | `SpeedDistance` | distance and offensive/defensive speed |
| `hustle` | hustle endpoint | contests, deflections, screen assists, loose balls, box-outs |

Tracking can return player/GP rows before tracking exists. In a 2012-13
CatchShoot probe, all tracking attempts were zero and percentages null;
2013-14 contained meaningful attempts. Nonempty data is not proof of
availability: require a positive measure denominator or non-null metric.
Hustle returned no 2014-15 rows. Its 2015-16 response had only 147 players
and at most two games, so 2016-17 is the first complete regular season.

Advanced totals were empty for 1995-96 and nonempty for 1996-97. Stats PBP
and V3 box scores worked for sampled 2010-11 game `0021000002`. NBA Live PBP
and box scores worked for sampled 2019-20-and-later games but failed for
sampled 2017-18, 2018-19, and 2010-11 games. Samples do not prove full-season
coverage. A 10-15 season core window is feasible while tracking/hustle keep
their narrower availability.

## Reliability and access

`nba_api` has no production retry, pacing, or cache layer. CourtIndex adds a
configurable interval, explicit timeout, and bounded retries only for
timeouts, connection failures, HTTP 408/429, and HTTP 5xx. It honors
`Retry-After`, does not retry ordinary permanent 4xx responses, and never
bypasses access controls. Cache keys contain provider, endpoint, normalized
non-secret parameters, and schema version. Raw-derived tables are written
atomically with metadata; PBP and box scores are per-game resume units.

Validation covers required-column subsets, unique keys, zero-padded game
IDs, empty responses, meaningful tracking denominators, and provider-specific
schemas. GameFinder output is deduplicated. Static `is_active` never
reconstructs a historical roster. Exact player lookup raises on zero or
multiple matches.

NBA.com does not publish a dependable public request quota. Its
[Terms of Use](https://www.nba.com/termsofuse) require attribution and limit
uses of statistics, comprehensive databases, and live or archived PBP. Phase
1 is private research; commercial distribution needs legal review and
possibly a licensed feed.

## References

- [`nba_api` endpoint guide](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoint_guide.md)
- [`LeagueDashPlayerStats`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguedashplayerstats.md)
- [`PlayerGameLogs`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/playergamelogs.md)
- [`LeagueGameFinder`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguegamefinder.md)
- [`PlayByPlayV3`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/playbyplayv3.md)
- [`BoxScoreTraditionalV3`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/boxscoretraditionalv3.md)
- [`LeagueDashPtStats`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguedashptstats.md)
- [`LeagueHustleStatsPlayer`](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguehustlestatsplayer.md)
- [`nba_api` schema findings](https://github.com/swar/nba_api/blob/master/docs/open_api_findings.md)
- [`pbpstats` provider comparison](https://pbpstats.readthedocs.io/en/latest/quickstart.html)
- [`pbpstats` package metadata](https://pypi.org/project/pbpstats/)
