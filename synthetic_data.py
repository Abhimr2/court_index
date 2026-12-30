from collections.abc import Iterator

import numpy as np
import pandas as pd


def synthetic_periods(
    seed: int = 42,
) -> Iterator[tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]]:
    rng = np.random.default_rng(seed)
    size = 360
    players = np.arange(90_000_000, 90_000_000 + size)
    age = rng.integers(19, 36, size)
    height, scoring, defending = rng.normal(size=(3, size))

    for year in range(2016, 2025):
        if year > 2016:
            age += 1
            development = np.where(age < 25, 0.12, np.where(age > 30, -0.17, 0))
            scoring += development + rng.normal(0, 0.25, size)
            defending += development + rng.normal(0, 0.25, size)
            departing = np.argsort(age + rng.normal(0, 5, size))[-45:]
            players[departing] = players.max() + np.arange(1, 46)
            age[departing] = rng.integers(19, 25, 45)
            height[departing], scoring[departing], defending[departing] = rng.normal(size=(3, 45))

        games = rng.integers(8, 83, size)
        rotation = 20 + 4 * scoring + 3 * defending + rng.normal(0, 7, size)
        minutes = np.round(games * rotation.clip(2, 38), 2)
        poss = np.rint(minutes * rng.uniform(1.95, 2.2, size)).astype(int)
        usage = (0.19 + 0.04 * scoring + rng.normal(0, 0.03, size)).clip(0.07, 0.38)
        attempts = rng.binomial(poss, usage * 0.77)
        threes = rng.binomial(attempts, (0.41 - 0.13 * height).clip(0.03, 0.85))
        twos = attempts - threes
        made3 = rng.binomial(threes, (0.35 + 0.03 * scoring).clip(0.18, 0.5))
        made2 = rng.binomial(twos, (0.52 + 0.04 * scoring + 0.03 * height).clip(0.3, 0.75))
        fta = rng.poisson(0.28 * attempts)
        ftm = rng.binomial(fta, (0.77 + 0.04 * scoring - 0.04 * height).clip(0.45, 0.96))

        def per_100(rate: np.ndarray | float) -> np.ndarray:
            return rng.poisson(poss * np.maximum(rate, 0.1) / 100)

        oreb = per_100(1.9 + 1.2 * height)
        dreb = per_100(5.7 + 1.7 * height + 0.4 * defending)
        ast = per_100(4.7 + 1.3 * scoring - 1.7 * height)
        stats = pd.DataFrame({
            "player_id": players, "season": f"{year}-{(year + 1) % 100:02d}",
            "season_type": "Regular Season", "age": age, "gp": games,
            "min": minutes, "poss": poss, "pts": 2 * made2 + 3 * made3 + ftm,
            "fgm": made2 + made3, "fga": attempts, "fg3m": made3, "fg3a": threes,
            "ftm": ftm, "fta": fta, "oreb": oreb, "dreb": dreb, "reb": oreb + dreb,
            "ast": ast, "tov": per_100(12 * usage), "stl": per_100(1.5 + 0.4 * defending),
            "blk": per_100(1 + 0.7 * height + 0.35 * defending), "pf": per_100(4.2),
            "usg_pct": usage, "ast_pct": (ast / (0.33 * poss)).clip(0, 1),
            "oreb_pct": (oreb / (0.44 * poss)).clip(0, 1),
            "dreb_pct": (dreb / (0.44 * poss)).clip(0, 1),
            "reb_pct": ((oreb + dreb) / (0.88 * poss)).clip(0, 1),
        })

        def tracked(missing: float = 0.04, **counts: np.ndarray) -> pd.DataFrame:
            table = pd.DataFrame({"PLAYER_ID": players, "MIN": minutes, **counts})
            return table.loc[rng.random(size) >= missing].reset_index(drop=True)

        # Partition made and missed shots separately to keep all shooting totals consistent.
        catch3 = rng.binomial(made3, 0.65)
        catch2 = rng.binomial(made2, 0.12)
        catch_miss = rng.binomial(threes - made3, 0.65) + rng.binomial(twos - made2, 0.12)
        pull3 = made3 - catch3
        pull2 = rng.binomial(made2 - catch2, 0.3)
        pull_miss = rng.binomial(attempts - made2 - made3 - catch_miss, 0.55)
        rim = per_100(6 + 2 * height)
        speed = rng.uniform(3.5, 4.8, size)
        tracking = {
            "catch-shoot": tracked(CATCH_SHOOT_FGA=catch3 + catch2 + catch_miss,
                                   CATCH_SHOOT_FGM=catch3 + catch2, CATCH_SHOOT_FG3M=catch3),
            "pull-up": tracked(PULL_UP_FGA=pull3 + pull2 + pull_miss,
                               PULL_UP_FGM=pull3 + pull2, PULL_UP_FG3M=pull3),
            "drives": tracked(DRIVES=per_100(10 + 2 * scoring - 3 * height)),
            "passing": tracked(PASSES_MADE=per_100(67 - 6 * height), POTENTIAL_AST=ast + per_100(5)),
            "defense": tracked(DEF_RIM_FGM=rng.binomial(rim, 0.6), DEF_RIM_FGA=rim),
            "rebounding": tracked(REB_CHANCES=oreb + dreb + per_100(7), REB=oreb + dreb),
            "speed-distance": tracked(DIST_MILES=speed * minutes / 60, AVG_SPEED=speed),
            "hustle": tracked(missing=0.13, DEFLECTIONS=per_100(3 + 0.8 * defending),
                              CONTESTED_SHOTS=per_100(13 + 3 * height), SCREEN_ASSISTS=per_100(2 + height)),
        }
        # Fictional same-period outcomes. The builder pairs these with earlier observations.
        labels = pd.DataFrame({
            "player_id": players,
            "offensive_rapm": 1.6 * scoring + rng.normal(0, 1.2, size),
            "defensive_rapm": 1.3 * defending + rng.normal(0, 1.2, size),
        })
        yield stats, tracking, labels
