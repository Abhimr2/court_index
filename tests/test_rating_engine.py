"""Lock the provisional rating scale, rounding and ranking contracts."""

import numpy as np
import pandas as pd
import pytest

from rating_engine import generate_player_ratings, impact_to_overall, rank_players


def test_anchors_interpolation_round_half_up_and_clamping():
    expected = {
        -100: 40, -8: 40, -7.9: 41, -6: 50, -4: 60, -2: 70, -1: 74,
        0: 78, 1: 82, 2: 85, 3: 88, 4: 90, 5: 92, 6: 94,
        7: 96, 8: 97, 9: 98, 10: 99, 100: 99,
    }
    for impact, rating in expected.items():
        assert impact_to_overall(impact) == rating
    ratings = [impact_to_overall(x) for x in np.linspace(-20, 20, 4001)]
    assert ratings == sorted(ratings)
    assert set(ratings) == set(range(40, 100))


def test_rank_unrounded_rapm_then_id_preserving_values_and_quality_flags():
    source = pd.DataFrame({
        "player_id": [4, 1, 3, 2],
        "total_rapm": [2.01, -1, 2, 2],
        "sample_quality": ["standard", pd.NA, "", "insufficient_data"],
    })
    ratings = generate_player_ratings(source)
    pd.testing.assert_series_equal(ratings["total_rapm"], source["total_rapm"])
    assert "overall_rating" not in source
    assert ratings["overall_rating"].tolist() == [85, 74, 85, 85]
    assert ratings["sample_quality"].tolist() == ["standard"] + ["insufficient_data"] * 3
    assert ratings["rating_scale_version"].str.contains("provisional-uncalibrated").all()
    ranked = rank_players(ratings)
    assert ranked["player_id"].tolist() == [4, 2, 3, 1]
    assert ranked["rank"].tolist() == [1, 2, 3, 4]
    pd.testing.assert_frame_equal(ranked, rank_players(ratings.iloc[::-1]))
    no_quality = generate_player_ratings(source.drop(columns="sample_quality"))
    assert no_quality["sample_quality"].eq("insufficient_data").all()


def test_reject_missing_nonfinite_and_ambiguous_inputs():
    for value in (None, True, np.nan, np.inf, -np.inf, "1.2"):
        with pytest.raises(ValueError, match="finite"):
            impact_to_overall(value)
    with pytest.raises(ValueError, match="total_rapm"):
        generate_player_ratings(pd.DataFrame())
    with pytest.raises(ValueError, match="one row"):
        rank_players(pd.DataFrame({"player_id": [2, 2], "total_rapm": [3, 1]}))
