"""Exercise Phase 1 eligibility and the sign and exposure contracts."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr

from lineup_collection import PLAYER_COLUMNS
from matrix_builder import (
    build_design_matrix,
    build_sample_weights,
    build_target_vector,
    create_player_index,
    filter_possessions,
)


def possession(number: int = 1, **changes: object) -> dict:
    return {
        **dict(zip(PLAYER_COLUMNS, range(1, 11))),
        "game_id": "0022400001", "game_date": "2024-10-22",
        "observation_id": f"obs-{number}", "possession_id": f"pos-{number}",
        "valid": True, "invalid_reason": None, "observation_type": "possession",
        "offensive_team_id": 101, "defensive_team_id": 102,
        "points": 0, "possessions": 1.0, **changes,
    }


def test_exclude_entire_split_before_filtering_invalid_or_zero_weight_stints():
    frame = pd.DataFrame([
        possession(1, observation_type="stint", valid=False, possessions=0),
        possession(2, possession_id="pos-1", points=3),
        possession(3, points=0),
        possession(3, game_id="0022400002", points=2),
        possession(4),
        possession(5, observation_id="obs-4"),
    ], index=[0] * 6)
    eligible = filter_possessions(frame)
    assert eligible["points"].tolist() == [0, 2]
    assert eligible.attrs["exclusions"] == {
        "input_rows": 6, "eligible_rows": 2, "excluded_rows": 4,
        "reasons": {"split_possession": 2, "duplicate_observation": 2},
        "split_rows": 2, "split_possessions": 1,
    }
    assert len(frame) == 6


@pytest.mark.parametrize(("changes", "reason"), [
    ({"off_player_1": pd.NA}, "invalid_lineup"),
    ({"off_player_1": 0}, "invalid_lineup"),
    ({"off_player_1": -1}, "invalid_lineup"),
    ({"off_player_1": 1.5}, "invalid_lineup"),
    ({"off_player_1": True}, "invalid_lineup"),
    ({"off_player_1": "unknown"}, "invalid_lineup"),
    ({"off_player_1": 21}, "unknown_player_id"),
    ({"off_player_1": 3}, "invalid_lineup"),
    ({"off_player_1": 10}, "invalid_lineup"),
    ({"valid": pd.NA}, "invalid_source"),
    ({"invalid_reason": "score mismatch"}, "invalid_source"),
    ({"observation_id": " "}, "missing_identifier"),
    ({"observation_type": "stint"}, "not_possession"),
    ({"possessions": 2}, "invalid_possession_count"),
    ({"points": None}, "invalid_points"),
    ({"points": -1}, "invalid_points"),
    ({"points": np.inf}, "invalid_points"),
    ({"game_date": "bad"}, "invalid_game_date"),
    ({"defensive_team_id": 101}, "invalid_teams"),
])
def test_ineligible_rows_are_audited(changes, reason):
    frame = pd.DataFrame([possession(**changes)])
    eligible = filter_possessions(frame, valid_player_ids=range(1, 11))
    assert eligible.empty
    assert eligible.attrs["exclusions"]["reasons"] == {reason: 1}


def test_numeric_strings_are_canonical_before_aggregation():
    frame = pd.DataFrame([
        possession(1, off_player_1="1.0", offensive_team_id="101", points="0", possessions="1"),
        possession(2, off_player_1="1", offensive_team_id="101.0", points="2", possessions="1"),
    ])
    eligible = filter_possessions(frame)
    assert eligible["points"].sum() == 2
    assert eligible["possessions"].sum() == 2
    assert eligible["offensive_team_id"].unique().tolist() == [101]
    assert eligible["off_player_1"].unique().tolist() == [1]


def test_sparse_layout_and_stable_player_index():
    rows = pd.DataFrame([possession(1, off_player_1=25), possession(2, def_player_1=25)])
    index = create_player_index(rows)
    assert index == create_player_index(rows.iloc[::-1])
    assert index == {pid: i for i, pid in enumerate([*range(1, 11), 25])}
    matrix = build_design_matrix(rows, index)
    assert isspmatrix_csr(matrix)
    assert matrix.shape == (2, 22)
    assert matrix.nnz == 20
    for i, row in rows.iterrows():
        expected = np.zeros(22)
        for slot in range(1, 6):
            expected[index[row[f"off_player_{slot}"]]] = 1
            expected[11 + index[row[f"def_player_{slot}"]]] = -1
        np.testing.assert_array_equal(matrix.getrow(i).toarray()[0], expected)


def test_direct_builders_reject_unknown_or_repeated_players_and_bad_offsets():
    rows = pd.DataFrame([possession()])
    index = create_player_index(rows)
    with pytest.raises(ValueError, match="Unknown player"):
        build_design_matrix(rows.assign(off_player_1=20), index)
    with pytest.raises(ValueError, match="distinct"):
        create_player_index(rows.assign(off_player_1=6))
    with pytest.raises(ValueError, match="distinct"):
        build_design_matrix(rows.assign(off_player_1=6), index)
    with pytest.raises(ValueError, match="unique positions"):
        build_design_matrix(rows, {**index, 1: 1})


def test_empty_well_formed_data_is_distinguished_from_a_missing_schema():
    empty = pd.DataFrame([possession()]).iloc[:0]
    assert filter_possessions(empty).empty
    assert create_player_index(empty) == {}
    assert build_design_matrix(empty, {}).shape == (0, 0)
    assert build_target_vector(empty).shape == build_sample_weights(empty).shape == (0,)
    with pytest.raises(ValueError, match="off_player_1"):
        filter_possessions(empty.drop(columns="off_player_1"))


def test_targets_use_points_per_100_and_weights_use_exposure():
    rows = pd.DataFrame({"points": [0, 2, 6], "possessions": [1, 1, 4]})
    np.testing.assert_array_equal(build_target_vector(rows), [0, 200, 150])
    np.testing.assert_array_equal(build_sample_weights(rows), [1, 1, 4])
    for bad_count in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive"):
            build_target_vector(rows.assign(possessions=bad_count))
    with pytest.raises(ValueError, match="Points"):
        build_target_vector(rows.assign(points=np.nan))
