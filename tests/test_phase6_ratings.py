import numpy as np
import pandas as pd
import pytest

from phase6_ratings import VERSION, fit_reference, load_reference, rate_history, save_ratings
from rating_conversion import calculate_z_scores, convert_to_rating, generate_court_index_ratings
from utils import load_cached_dataset, read_metadata, write_metadata


def _snapshot(day="2024-11-01"):
    return pd.DataFrame({
        "player_id": [101, 102, 103, 104, 105],
        "season": "2024-25", "rating_date": day, "is_synthetic": True,
        "offensive_rapm": [-2., -2., 2., 2., 30.], "defensive_rapm": [-1.5, 1.5, -1.5, 1.5, 5.],
        "offensive_possessions": [500., 500., 500., 500., 499.],
        "defensive_possessions": 600., "total_std": [0., .5, .5, 1., 4.],
    })


@pytest.fixture
def reference():
    return fit_reference(_snapshot(), cutoff="2024-11-02", synthetic=True)


def test_original_distribution_and_z_formula_preserved(reference):
    assert reference["eligible_players"] == 4 and reference["excluded_players"] == 1
    assert reference["distribution"]["overall"] == {"mean": 0., "std": 2.5}
    assert reference["distribution"]["offense"] == {"mean": 0., "std": 2.}
    np.testing.assert_array_equal(convert_to_rating([-5, -3, -2, -1, 0, 1, 2, 3, 5]),
                                  [40, 51, 59, 67, 75, 83, 91, 99, 99])
    ratings = convert_to_rating(np.linspace(-20, 20, 2001))
    assert np.all(np.diff(ratings) >= 0) and set(ratings) == set(range(40, 100))
    assert fit_reference(_snapshot().iloc[::-1], cutoff="2024-11-02", synthetic=True) == reference


@pytest.mark.parametrize("invalid", [
    {"base_rating": np.nan}, {"rating_scale": np.inf}, {"rating_scale": 0},
    {"max_rating": 40}, {"min_rating": -np.inf}, {"min_rating": 40.5},
])
def test_invalid_conversion_parameters_rejected(invalid):
    with pytest.raises(ValueError):
        convert_to_rating([0, 1], **invalid)
    with pytest.raises(ValueError):
        calculate_z_scores([1], 0., 0.)


def test_reference_date_and_independent_mode_guards(reference):
    with pytest.raises(ValueError, match="strictly before"):
        fit_reference(_snapshot(), cutoff="2024-11-01", synthetic=True)
    with pytest.raises(ValueError, match="strictly before"):
        fit_reference(_snapshot().assign(rating_date=["2024-11-01"] * 4 + ["2024-11-03"]),
                      cutoff="2024-11-02", synthetic=True)
    with pytest.raises(ValueError, match="precede"):
        rate_history(_snapshot(), reference, synthetic=True)
    with pytest.raises(ValueError, match="provenance"):
        rate_history(_snapshot("2024-11-02").assign(is_synthetic=False), reference, synthetic=True)
    with pytest.raises(ValueError, match="provenance"):
        rate_history(_snapshot("2024-11-02"), reference, synthetic=False)
    with pytest.raises(ValueError, match="Insufficient eligible"):
        fit_reference(_snapshot().assign(is_synthetic=False), cutoff="2024-11-02", synthetic=False)


@pytest.mark.parametrize("changes", [
    {"player_id": [1, 2, 3, 4, 4]}, {"player_id": [1, 2, 3, 4, 0]},
    {"offensive_rapm": np.nan}, {"defensive_possessions": -1}, {"offensive_possessions": np.nan},
    {"games_played": 2.5}, {"minutes_played": np.inf}, {"total_std": -1},
    {"observation_date": "2024-11-03"}, {"dataset_provenance": "real"},
])
def test_invalid_player_snapshot(reference, changes):
    with pytest.raises(ValueError):
        rate_history(_snapshot("2024-11-02").assign(**changes), reference, synthetic=True)


def test_fixed_reference_replaces_legacy_fields_and_uses_unrounded_impact(reference):
    data = _snapshot("2024-11-02").assign(
        rank=1, rating_scale_version="legacy", overall_rating=40,
        offensive_rapm=[1., 1.02, 0., 0., 5.], defensive_rapm=[0., 0., -1., -1., 3.],
    )
    data = data.rename(columns={"rating_date": "date"})
    result, report = rate_history(data, reference, synthetic=True)
    lookup = result.set_index("player_id")
    assert "rank" not in result
    assert result.rating_scale_version.eq(VERSION).all()
    assert lookup.loc[102, "overall_rating"] == lookup.loc[101, "overall_rating"]
    assert lookup.loc[102, "overall_rank"] == 1 and lookup.loc[101, "overall_rank"] == 2
    assert lookup.loc[103, "overall_rank"] == lookup.loc[104, "overall_rank"] == 3
    assert lookup.loc[105, "is_provisional"] and pd.isna(lookup.loc[105, "overall_rank"])
    assert report["latest"]["provisional"] == 1 and report["latest"]["eligible"] == 4
    assert report["stability"]["overall"]["mean_absolute_change"] is None
    assert result[["team", "player_name", "minutes_played", "games_played"]].isna().all().all()
    assert result["rating_lower_bound"].le(result["overall_rating"]).all()
    assert result["overall_rating"].le(result["rating_upper_bound"]).all()
    assert lookup.loc[101, "rating_interval_width"] == 0


def test_uncertainty_verified_against_covariance(reference):
    data = _snapshot("2024-11-02").assign(
        offensive_std=1., defensive_std=2., offensive_defensive_covariance=-.5, total_std=2.)
    result, _ = rate_history(data, reference, synthetic=True)
    assert result["total_std"].eq(2.).all()
    with pytest.raises(ValueError, match="covariance"):
        rate_history(data.assign(total_std=np.sqrt(5.)), reference, synthetic=True)


def test_daily_stability_saturation_and_future_invariance(reference):
    first = _snapshot("2024-11-02")
    second = _snapshot("2024-11-04").iloc[1:].assign(defensive_rapm=-50.)
    third = _snapshot("2024-11-08")
    history, report = rate_history(pd.concat([third, second, first]), reference, synthetic=True)
    initial, _ = rate_history(first, reference, synthetic=True)
    pd.testing.assert_frame_equal(initial, history.iloc[:5])
    assert report["stability"]["overall"]["consecutive_pairs"] == 8
    assert report["by_date"][1]["all_ratings"][-1]["players_40"] == 4
    assert report["by_date"][1]["eligible_ratings"][-1]["boundary_fraction"] == 1.
    assert report["latest"]["all_ratings"][-1]["p50"] == float(initial.overall_rating.median())


def test_versioned_export_and_checked_reload(reference, tmp_path):
    data = _snapshot("2024-11-02").assign(
        player_name=["A", "B", "C", "D", "E"], team="AAA", games_played=10, minutes_played=252.5)
    ratings, report = rate_history(data, reference, synthetic=True)
    files = save_ratings(tmp_path / "synthetic", ratings, reference, report)
    pd.testing.assert_frame_equal(load_cached_dataset(files["parquet"]), ratings)
    assert load_cached_dataset(files["csv"]) is not None
    assert read_metadata(files["distribution"]) == report
    assert load_reference(files["reference"], synthetic=True) == reference
    with pytest.raises(ValueError, match="scope"):
        save_ratings(tmp_path / "real", ratings, reference, report)
    with pytest.raises(ValueError, match="provenance"):
        load_reference(files["reference"])
    changed = read_metadata(files["reference"])
    changed["distribution"]["offense"]["std"] = 99.
    write_metadata(files["reference"], changed)
    with pytest.raises(ValueError, match="checksum"):
        load_reference(files["reference"], synthetic=True)


def test_raw_conversion_rejects_duplicate_player_and_nonfinite_uncertainty(reference):
    for table in (_snapshot().assign(total_std=np.inf), _snapshot().assign(player_id=100)):
        with pytest.raises(ValueError):
            generate_court_index_ratings(table, reference["distribution"])
