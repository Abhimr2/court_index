import numpy as np
import pandas as pd
import pytest

from dynamic_adjustments import (
    build_aging_vector, build_inactivity_vector, get_aging_rates, get_inactivity_multiplier,
    transition_adjustments,
)


@pytest.mark.parametrize("age, rates", [
    (22.999, (0.8, 0.5)), (23, (0.4, 0.25)), (26, (0., 0.)),
    (30, (-0.3, -0.4)), (34, (-0.6, -0.8)),
])
def test_annual_rates_change_on_birthday(age, rates):
    assert get_aging_rates(age) == rates


@pytest.mark.parametrize("gap, multiplier", [
    (0, 1.), (7, 1.), (8, 1.25), (30, 1.25), (31, 1.5), (90, 1.5), (91, 2.),
])
def test_inactivity_multiplier_boundaries(gap, multiplier):
    assert get_inactivity_multiplier(gap) == multiplier


def test_snapshot_vectors_use_player_order_and_neutral_fallbacks():
    index = {301: 2, 407: 0, 120: 1, 505: 3}
    ages = {301: 30, 407: 21, 120: pd.NA}
    appearances = {301: "2024-01-01", 407: "2024-03-31", 505: pd.NaT}
    np.testing.assert_allclose(build_aging_vector(index, ages), [.8, 0., -.3, 0., .5, 0., -.4, 0.])
    np.testing.assert_allclose(build_inactivity_vector(index, appearances, "2024-04-02"), [1, 1, 2, 1] * 2)
    drift, variance = transition_adjustments(
        index, "2024-04-02", "2024-04-04", player_ages=ages, last_played_dates=appearances,
    )
    np.testing.assert_allclose(drift, build_aging_vector(index, ages) * 2 / 365.25)
    np.testing.assert_allclose(variance, [2, 2, 4, 2] * 2)


def test_calendar_birthdays_and_inactivity_integrate_across_several_boundaries():
    index = {17: 0, 19: 1}
    metadata = dict(birth_dates={17: "2001-01-11", 19: "1994-01-31"},
                    last_played_dates={17: "2024-01-01", 19: "2023-12-26"})
    start, middle, end = "2024-01-01", "2024-02-28", "2024-04-10"
    drift, variance = transition_adjustments(index, start, end, **metadata)
    expected = np.array([10*.8 + 90*.4, 70*(-.3), 10*.5 + 90*.25, 70*(-.4)]) / 365.25
    np.testing.assert_allclose(drift, expected)
    expected_days = [7 + 23*1.25 + 60*1.5 + 10*2, 1 + 23*1.25 + 60*1.5 + 16*2]
    np.testing.assert_allclose(variance, expected_days * 2)
    first = transition_adjustments(index, start, middle, **metadata)
    second = transition_adjustments(index, middle, end, **metadata)
    np.testing.assert_allclose(first[0] + second[0], drift)
    np.testing.assert_allclose(first[1] + second[1], variance)


def test_leap_day_birth_uses_february_28_and_overrides_approximate_age():
    drift, _ = transition_adjustments(
        {1: 0}, "2023-02-27", "2023-03-02", birth_dates={1: "2000-02-29"}, player_ages={1: 40},
    )
    np.testing.assert_allclose(drift * 365.25, [.8 + 2*.4, .5 + 2*.25])


def test_fractional_age_fallback_and_independent_strengths():
    options = dict(birth_dates={1: None}, player_ages={1: 26 - 2/365.25},
                   last_played_dates={1: "2023-01-01"})
    args = ({1: 0}, "2024-01-01", "2024-01-05")
    drift, variance = transition_adjustments(*args, aging_strength=.5, inactivity_strength=0, **options)
    np.testing.assert_allclose(drift * 365.25, [.4, .25])
    np.testing.assert_allclose(variance, 4)
    drift, variance = transition_adjustments(*args, aging_strength=0, inactivity_strength=.5, **options)
    np.testing.assert_allclose(drift, 0)
    np.testing.assert_allclose(variance, 6)


def test_inactivity_only_increases_uncertainty_and_zero_time_is_neutral():
    metadata = dict(last_played_dates={1: "2022-03-01"}, player_ages={1: np.nan})
    args = ({1: 0}, "2024-01-01")
    drift, variance = transition_adjustments(*args, "2024-02-01", **metadata)
    np.testing.assert_array_equal(drift, [0., 0.])
    np.testing.assert_equal(variance, [62., 62.])
    drift, variance = transition_adjustments(*args, "2024-01-01", **metadata)
    np.testing.assert_array_equal(drift, [0., 0.])
    np.testing.assert_array_equal(variance, [0., 0.])


@pytest.mark.parametrize("pending", [
    {"player_ages": {1: -1}}, {"birth_dates": {1: "2026-01-01"}},
    {"last_played_dates": {1: "2024-01-02"}}, {"aging_strength": np.inf},
    {"inactivity_strength": -1}, {"player_ages": [24]},
    {"last_played_dates": {1: "2023-12-31T18:00:00"}},
])
def test_invalid_adjustment_inputs_are_rejected(pending):
    with pytest.raises(ValueError):
        transition_adjustments({1: 0}, "2024-01-01", "2024-01-10", **pending)


@pytest.mark.parametrize("invalid", [-1, np.nan, np.inf, True, "10"])
def test_scalar_inputs_require_finite_nonnegative_numbers(invalid):
    with pytest.raises(ValueError):
        get_aging_rates(invalid)
    with pytest.raises(ValueError):
        get_inactivity_multiplier(invalid)
