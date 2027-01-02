from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from datetime import date
from numbers import Real

import numpy as np
import pandas as pd

from rapm import _check_index

AGE_BREAKS = (23, 26, 30, 34)
ANNUAL_RATES = ((0.8, 0.5), (0.4, 0.25), (0.0, 0.0), (-0.3, -0.4), (-0.6, -0.8))
INACTIVITY_BREAKS = (7, 30, 90)
MULTIPLIERS = (1.0, 1.25, 1.5, 2.0)


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be nonnegative and finite.")
    return float(value)


def _date(value):
    if not isinstance(value, (date, str, np.datetime64)):
        raise ValueError("Expected a calendar date.")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is not None or stamp != stamp.normalize():
        raise ValueError("Expected a timezone-free calendar date.")
    return stamp.date()


def _validate_inputs(player_index, *tables):
    if not isinstance(player_index, Mapping):
        raise ValueError("Expected a player index.")
    _check_index(player_index, 2 * len(player_index))
    if any(table is not None and not isinstance(table, Mapping) for table in tables):
        raise ValueError("Player metadata must be keyed by player ID.")


def _known(table, player):
    value = None if table is None else table.get(player)
    if not pd.api.types.is_scalar(value):
        raise ValueError("Expected a scalar value per player.")
    return None if pd.isna(value) else value


def get_aging_rates(age):
    return ANNUAL_RATES[bisect_right(AGE_BREAKS, _nonnegative(age, "Age"))]


def build_aging_vector(player_index, player_ages):
    _validate_inputs(player_index, player_ages)
    n = len(player_index)
    aging_vector = np.zeros(2 * n)
    for player_id, index in player_index.items():
        age = _known(player_ages, player_id)
        if age is None or (isinstance(age, Real) and not np.isfinite(age)):
            continue
        aging_vector[index], aging_vector[n + index] = get_aging_rates(age)
    return aging_vector


def get_inactivity_multiplier(days_inactive):
    days = _nonnegative(days_inactive, "Inactivity duration")
    return MULTIPLIERS[bisect_left(INACTIVITY_BREAKS, days)]


def build_inactivity_vector(player_index, last_played_dates, current_date):
    _validate_inputs(player_index, last_played_dates)
    n = len(player_index)
    current_date = _date(current_date)
    multipliers = np.ones(2 * n)
    for player_id, index in player_index.items():
        last_played = _known(last_played_dates, player_id)
        if last_played is None:
            continue
        days_inactive = (current_date - _date(last_played)).days
        multipliers[index] = multipliers[n + index] = get_inactivity_multiplier(days_inactive)
    return multipliers


def _durations(crossings, days):
    previous = 0.0
    for crossing in crossings:
        boundary = min(days, max(0.0, crossing))
        yield boundary - previous
        previous = boundary
    yield days - previous


def _birthday(born, age):
    try:
        return born.replace(year=born.year + age)
    except ValueError:
        # Feb 29 anniversaries fall on Feb 28 in a non-leap year.
        return born.replace(year=born.year + age, day=28)


def transition_adjustments(
    player_index, start, end, *, player_ages=None, birth_dates=None, last_played_dates=None,
    aging_strength=1.0, inactivity_strength=1.0,
):
    _validate_inputs(player_index, player_ages, birth_dates, last_played_dates)
    start, end = _date(start), _date(end)
    days = (end - start).days
    if days < 0:
        raise ValueError("Cannot predict backward in time.")
    aging = _nonnegative(aging_strength, "Aging strength")
    inactivity = _nonnegative(inactivity_strength, "Inactivity strength")
    n = len(player_index)
    drift = np.zeros(2 * n)
    variance_days = np.full(2 * n, float(days))

    for player, i in player_index.items():
        last = _known(last_played_dates, player)
        if last is not None:
            gap = (start - _date(last)).days
            if gap < 0:
                raise ValueError("Last appearance must be available at the start of the transition.")
            boundaries = (limit - gap for limit in INACTIVITY_BREAKS)
            excess = sum(span * (scale - 1) for span, scale in
                         zip(_durations(boundaries, days), MULTIPLIERS, strict=True))
            variance_days[i] = variance_days[n + i] = days + inactivity * excess

        birth = _known(birth_dates, player)
        if birth is not None:
            born = _date(birth)
            if born > start:
                raise ValueError("Birth date is later than the state date.")
            crossings = ((_birthday(born, age) - start).days for age in AGE_BREAKS)
        else:
            age = _known(player_ages, player)
            if age is None or (isinstance(age, Real) and not np.isfinite(age)):
                continue
            current_age = _nonnegative(age, "Age")
            crossings = ((limit - current_age) * 365.25 for limit in AGE_BREAKS)
        for span, (offense, defense) in zip(_durations(crossings, days), ANNUAL_RATES, strict=True):
            drift[i] += span * offense
            drift[n + i] += span * defense

    drift *= aging / 365.25
    if not np.isfinite(drift).all() or not np.isfinite(variance_days).all():
        raise ValueError("Nonfinite age or inactivity adjustments.")
    return drift, variance_days
