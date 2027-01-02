import numpy as np
import pandas as pd

from lineup_collection import PLAYER_COLUMNS, _finalize
from matrix_builder import _lineup_array, _numbers
from phase6_collection import checked_source, source_path
from utils import validate_season

PBP_COLUMNS = [
    "game_id", "season", "period", "order_index", "score_home", "score_away",
    "is_substitution", "possession_number", "action_type", "team_id", "person_id",
]
ARCHIVE_COLUMNS = [
    "game_id", "season", "period", "possession_number", "offense_team_id",
    "defense_team_id", "start_order_index", "end_order_index", "points",
    "count_as_possession", "lineup_source", *PLAYER_COLUMNS,
]
KEY = ["game_id", "possession_number"]
TEAM = ["game_id", "team_id"]


def _require(frame, columns, name):
    missing = sorted(set(columns) - set(frame))
    if missing or not frame.columns.is_unique:
        raise ValueError(f"Missing or duplicate {name} columns: {missing}")
    if (("is_synthetic" in frame and not frame.is_synthetic.eq(False).fillna(False).all())
            or ("dataset_provenance" in frame and not frame.dataset_provenance.eq("real").fillna(False).all())):
        raise ValueError(f"Expected real {name} only")


def _invalid_numbers(frame, columns, minimum=0):
    bad = np.zeros(len(frame), dtype=bool)
    for key in columns:
        v = _numbers(frame[key])
        bad |= ~np.isfinite(v) | (v < minimum) | (v >= 2**53) | (v != np.floor(v))
    return bad


def _events(pbp, possessions, players):
    # Order indexes are local to a game. The archive assigns dead-ball events to
    # the next possession, so a leading timeout/substitution is not a split.
    scores = pbp[["score_home", "score_away"]].apply(pd.to_numeric, errors="coerce").astype(float)
    # Older feeds use 0-0 as a placeholder on non-scoring plays.
    zero = scores.eq(0).all(axis=1) & pbp.order_index.ne(0) & ~pbp.action_type.eq("Made Shot")
    scores.loc[zero] = np.nan
    # A few period summaries repeat a previous quarter's score. Prefer the
    # preceding live score only on a monotone rollback in a period marker.
    # This score must still match the boxes, logs and possession totals.
    previous = scores.mask(pbp.action_type.eq("period")).groupby(pbp.game_id, sort=False).ffill()
    stale = pbp.action_type.eq("period") & scores.le(previous).all(axis=1) & scores.lt(previous).any(axis=1)
    scores.loc[stale] = np.nan
    scores = scores.groupby(pbp.game_id, sort=False).ffill()
    final = scores.set_axis(pbp.game_id)
    final = final[~final.index.duplicated(keep="last")]
    deltas = scores - scores.groupby(pbp.game_id, sort=False).shift(fill_value=0)
    events = pbp.assign(
        home_change=deltas.score_home, away_change=deltas.score_away,
        sub_order=pbp.order_index.where(pbp.is_substitution.eq(True)),
        action_order=pbp.order_index.where(~pbp.action_type.isin(
            ["Timeout", "Substitution", "Instant Replay", "period"]
        )),
    )
    links = events.groupby(KEY, sort=False).agg(
        start=("order_index", "min"), end=("order_index", "max"), rows=("order_index", "size"),
        first_period=("period", "min"), last_period=("period", "max"),
        last_sub=("sub_order", "max"), first_action=("action_order", "min"),
        home_change=("home_change", "sum"), away_change=("away_change", "sum"),
    )
    lookup = pd.MultiIndex.from_frame(possessions[KEY])
    linked = links.reindex(lookup).reset_index(drop=True)

    # Check principal actors against the appropriate team's five. Team rebounds
    # and team turnovers carry a team ID instead of an individual player ID.
    actor = events.loc[events.action_type.isin(
        ["Made Shot", "Missed Shot", "Free Throw", "Rebound", "Turnover", "Jump Ball"]
    ) & events.possession_number.notna() & events.person_id.gt(0)]
    pos = lookup.get_indexer(pd.MultiIndex.from_frame(actor[KEY]))
    actor = actor.loc[pos >= 0]
    pos = pos[pos >= 0]
    person = actor.person_id.to_numpy()
    team = actor.team_id.to_numpy()
    offense = possessions.offense_team_id.to_numpy()[pos]
    defense = possessions.defense_team_id.to_numpy()[pos]
    matches = ((team == offense) & (person[:, None] == players[pos, :5]).any(axis=1)
               | (team == defense) & (person[:, None] == players[pos, 5:]).any(axis=1))
    mismatched = np.zeros(len(possessions), dtype=bool)
    mismatched[pos[~matches & (person != offense) & (person != defense)]] = True
    return final, linked, mismatched, links.index.difference(lookup), sorted(pbp.loc[stale, "game_id"].unique())


def _neutral_sites(games, boxes, final):
    corrected = []
    if not {"matchup", "team_abbreviation"}.issubset(boxes):
        return corrected
    # On some neutral courts LeagueGameFinder repeats "AWAY @ HOME" on
    # both rows. The generic schedule fallback can reverse those teams.
    repeated = boxes[boxes.duplicated(["game_id", "matchup"], keep=False)]
    for game, group in repeated.groupby("game_id"):
        if len(group) != 2 or game not in final.index:
            continue
        names = str(group.matchup.iloc[0]).split(" @ ")
        if len(names) != 2 or set(names) != set(group.team_abbreviation):
            continue
        away, home = group.set_index("team_abbreviation").loc[names].to_dict("records")
        if (games.at[game, "home_team_id"] == away["team_id"]
                and games.at[game, "away_team_id"] == home["team_id"]
                and final.at[game, "score_home"] == home["pts"]
                and final.at[game, "score_away"] == away["pts"]):
            games.loc[game, ["home_team_id", "away_team_id"]] = [home["team_id"], away["team_id"]]
            corrected.append(game)
    return corrected


def validated_possessions(archive, pbp, games, logs, team_boxes, *, season):
    year = int(validate_season(season)[:4])
    boxes = team_boxes.rename(columns=str.lower)
    _require(games, ["game_id", "game_date", "home_team_id", "away_team_id"], "schedule")
    _require(boxes, [*TEAM, "pts", "game_date"], "team boxes")
    _require(logs, [*TEAM, "player_id", "game_date", "pts", "season"], "player logs")
    _require(archive, ARCHIVE_COLUMNS, "archive")
    _require(pbp, PBP_COLUMNS, "play-by-play")
    dates = pd.to_datetime(games.game_date, errors="coerce")
    if (games.empty or games.game_id.duplicated().any()
            or not games.game_id.astype("string").str.fullmatch(r"\d{10}").fillna(False).all()
            or _invalid_numbers(games, ["home_team_id", "away_team_id"], 1).any()
            or games.home_team_id.eq(games.away_team_id).any()
            or not dates.dt.year.isin([year, year + 1]).all()):
        raise ValueError("Expected a unique, dated NBA schedule with two different teams per game")
    games = games.assign(game_date=dates).set_index("game_id")
    ids = games.index
    a = archive.loc[archive.game_id.isin(ids), ARCHIVE_COLUMNS].copy()
    p = pbp.loc[pbp.game_id.isin(ids), PBP_COLUMNS].sort_values(["game_id", "order_index"], ignore_index=True)
    logs = logs.loc[logs.game_id.isin(ids)].copy()
    boxes = boxes.loc[boxes.game_id.isin(ids)].copy()
    rejected = {}

    def reject(reason, bad_ids):
        values = sorted(set(bad_ids))
        if values:
            rejected[reason] = values

    for name, data, key in [("boxes", boxes, TEAM), ("logs", logs, ["game_id", "player_id"]),
                            ("archive", a, KEY), ("pbp", p, ["game_id", "order_index"])]:
        reject(f"missing_{name}", ids.difference(data.game_id))
        reject(f"duplicate_{name}", data.loc[data.duplicated(key), "game_id"])
    for name, data in [("boxes", boxes), ("logs", logs)]:
        mismatch = (pd.to_datetime(data.game_date, errors="coerce").ne(data.game_id.map(games.game_date))
                    | ~(data.team_id.eq(data.game_id.map(games.home_team_id))
                        | data.team_id.eq(data.game_id.map(games.away_team_id))))
        reject(f"invalid_{name}", data.loc[mismatch.fillna(True) | _invalid_numbers(data, ["pts"]), "game_id"])
        data["pts"] = _numbers(data.pts)
    reject("invalid_player_log", logs.loc[~logs.season.eq(season).fillna(False)
                                         | _invalid_numbers(logs, ["player_id"], 1), "game_id"])
    for frame, name in [(a, "archive"), (p, "pbp")]:
        reject(f"wrong_{name}_season", frame.loc[~frame.season.eq(year + 1).fillna(False), "game_id"])
    a["points"] = _numbers(a.points)
    reject("invalid_archive", a.loc[_invalid_numbers(a, ["points", "start_order_index", "end_order_index"])
           | _invalid_numbers(a, ["period", "possession_number"], 1)
           | ~a.count_as_possession.isin([True, False]), "game_id"])
    reject("invalid_pbp", p.loc[_invalid_numbers(p, ["order_index"]) | _invalid_numbers(p, ["period"], 1)
           | ~p.is_substitution.isin([True, False])
           | p.is_substitution.ne(p.action_type.eq("Substitution")).fillna(True), "game_id"])
    reject("incomplete_pbp", p.loc[p.groupby("game_id").cumcount().ne(p.order_index)
                                    | p.groupby("game_id").period.transform("nunique").lt(4), "game_id"])
    # Keep the original counts. Duplicates disqualify the entire game before
    # de-duplicating keys for the subsequent one-to-one joins.
    counts = {"archive_rows": len(a), "counted_possessions": int(a.count_as_possession.eq(True).sum()),
              "archive_games": a.game_id.nunique(), "play_by_play_games": p.game_id.nunique(),
              "pbp_events": len(p), "substitutions": int(p.is_substitution.eq(True).sum())}
    a = a.drop_duplicates(KEY).reset_index(drop=True)
    players, valid = _lineup_array(a)
    final, events, invalid_actor, extra, stale = _events(p, a, players)
    corrected = _neutral_sites(games, boxes, final)
    home = a.game_id.map(games.home_team_id)
    away = a.game_id.map(games.away_team_id)
    home_offense = a.offense_team_id.eq(home)
    team_match = ((home_offense & a.defense_team_id.eq(away))
                  | (a.offense_team_id.eq(away) & a.defense_team_id.eq(home)))
    reject("invalid_teams", a.loc[~team_match.fillna(False), "game_id"])
    reject("unmatched_pbp_possession", extra.get_level_values("game_id"))

    # Reconcile *both* teams before excluding any free-throw trips or other
    # ambiguous possessions. Missing scores must never become zero.
    official = boxes.drop_duplicates(TEAM).set_index(TEAM).pts
    logged = logs.groupby(TEAM).pts.sum(min_count=1)
    reconstructed = a.groupby(["game_id", "offense_team_id"]).points.sum(min_count=1)
    for side in ["home", "away"]:
        team_key = pd.MultiIndex.from_arrays([ids, games[f"{side}_team_id"]])
        actual = official.reindex(team_key).to_numpy()
        for source, values in [("archive", reconstructed.reindex(team_key)), ("logs", logged.reindex(team_key)),
                               ("pbp", final[f"score_{side}"].reindex(ids))]:
            reject(f"{side}_{source}_score", ids[actual != values.to_numpy()])
    verified = ids.difference({game for group in rejected.values() for game in group})
    reasons = pd.Series(pd.NA, index=a.index, dtype="string")

    def exclude(mask, reason):
        reasons.loc[reasons.isna() & mask] = reason

    exclude(~a.game_id.isin(verified), "rejected_game")
    exclude(~a.count_as_possession.eq(True), "not_counted")
    exclude(~a.lineup_source.isin(["rotation", "quarter_box"]), "unknown_lineup_source")
    exclude(~valid, "invalid_lineup")
    exclude((events.start != a.start_order_index) | (events.end != a.end_order_index)
            | (events.rows != events.end - events.start + 1) | (events.first_period != a.period)
            | (events.last_period != a.period), "unmatched_events")
    exclude(events.last_sub.notna() & (events.first_action.isna() | (events.last_sub > events.first_action)),
            "mid_possession_substitution")
    exclude(invalid_actor, "actor_not_in_lineup")
    for side, change in [(home_offense, events.home_change), (~home_offense, events.away_change)]:
        exclude(change.ne(a.points.where(side, 0)), "ambiguous_points")
    roster = logs.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"]).team_id
    for i, column in enumerate(PLAYER_COLUMNS):
        expected = a.offense_team_id if i < 5 else a.defense_team_id
        observed = roster.reindex(pd.MultiIndex.from_arrays([a.game_id, a[column]])).reset_index(drop=True)
        exclude(~observed.eq(expected).fillna(False), "player_team_mismatch")

    result = a.loc[reasons.isna()].sort_values(["game_id", "possession_number"]).rename(columns={
        "offense_team_id": "offensive_team_id", "defense_team_id": "defensive_team_id",
        "start_order_index": "start_event_number", "end_order_index": "end_event_number",
    })
    identifier = result.game_id + ":p" + result.possession_number.astype(str)
    result = result.assign(
        game_date=result.game_id.map(games.game_date), season=season, season_type="Regular Season",
        observation_id=identifier, possession_id=identifier, observation_type="possession", possessions=1,
        home_offense=home_offense.loc[result.index], source="sportsdataverse_hoopR", valid=True,
    )
    eligible = _finalize(result).assign(lineup_source=result.lineup_source, is_synthetic=False,
                                        dataset_provenance="real").sort_values("game_date", kind="stable", ignore_index=True)
    audit = {
        **counts, "season": season, "scheduled_games": len(ids), "score_verified_games": len(verified),
        "eligible_games": eligible.game_id.nunique(), "eligible_possessions": len(eligible),
        "eligible_players": len(np.unique(players[reasons.isna().to_numpy()])),
        "first_date": None if eligible.empty else eligible.game_date.min().date().isoformat(),
        "last_date": None if eligible.empty else eligible.game_date.max().date().isoformat(),
        "rejected_games": rejected, "excluded_rows": counts["archive_rows"] - len(eligible),
        "exclusion_counts": reasons.value_counts().to_dict(),
        "lineup_sources": a.lineup_source.fillna("unknown").value_counts().to_dict(),
        "no_eligible_plays": sorted(set(verified) - set(eligible.game_id)),
        "corrected_neutral_sites": corrected, "stale_period_score_games": stale,
    }
    if counts["archive_rows"] > len(a):
        audit["exclusion_counts"]["duplicate_archive_rows"] = counts["archive_rows"] - len(a)
    return eligible, audit


def selection_audit(root, season, frame):
    def read(name, layer, columns):
        path = source_path(root, season, name, layer)
        checked_source(path, name)
        return pd.read_parquet(path, columns=columns)

    schedule = read("game_ids", "processed", ["game_id"])
    rows = read("phase6-possessions", "raw", [
        "game_id", "possession_number", "count_as_possession", "points", "fta",
    ])
    # Keep games rejected at validation in the provider denominator. Games
    # absent from the archive have no observable possession or free-throw count.
    rows = rows.loc[rows.game_id.isin(schedule.game_id) & rows.count_as_possession.eq(True)].copy()
    rows.index = rows.game_id + ":p" + rows.possession_number.astype(str)
    selected = rows.index.isin(frame.possession_id)
    matched = rows.loc[selected]
    if (frame.empty or not frame.season.eq(season).fillna(False).all()
            or not frame.is_synthetic.eq(False).fillna(False).all()
            or frame.possession_id.duplicated().any() or len(matched) != len(frame)
            or matched.index.has_duplicates
            or not matched.points.eq(frame.set_index("possession_id").points.reindex(matched.index)).fillna(False).all()):
        raise ValueError("Eligible possession identities, scope or scores disagree with the archive")

    def summary(sample):
        n = len(sample)
        total = int(sample.points.sum()) if sample.points.notna().all() else None
        attempts = int(sample.fta.sum()) if sample.fta.notna().all() else None
        return {"games": sample.game_id.nunique(), "possessions": n, "points": total, "fta": attempts,
                "points_per_100": 100 * total / n if n and total is not None else None}

    counted = summary(rows)
    eligible = summary(matched)
    return {
        "counted": counted, "eligible": eligible, "excluded": summary(rows.loc[~selected]),
        "possession_exclusion_rate": 1 - len(matched) / len(rows),
        "fta_retention_rate": eligible["fta"] / counted["fta"] if counted["fta"] else None,
        "eligible_minus_counted_per_100": (eligible["points_per_100"] - counted["points_per_100"]
                                          if counted["points"] is not None else None),
    }
