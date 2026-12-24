from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from utils import (
    CollectionError,
    RequestConfig,
    RequestPacer,
    build_metadata,
    dataset_path,
    load_cached_dataset,
    load_dataframe,
    metadata_path,
    normalize_game_id,
    request_with_retry,
    save_dataframe,
    save_dataset,
    validate_season,
    validate_season_type,
)


def _no_wait_pacer() -> RequestPacer:
    return RequestPacer(0, sleep=lambda _: None)


@pytest.mark.parametrize(
    ("season", "expected"),
    [("2024-25", "2024-25"), ("1999-00", "1999-00")],
)
def test_validate_season_accepts_consecutive_years(season: str, expected: str) -> None:
    assert validate_season(season) == expected


@pytest.mark.parametrize("season", ["2024", "24-25", "2024-26", "2024/25", None])
def test_validate_season_rejects_invalid_values(season: object) -> None:
    with pytest.raises(ValueError):
        validate_season(season)  # type: ignore[arg-type]


def test_scope_and_paths_are_deterministic(tmp_path: Path) -> None:
    assert validate_season_type("regular_season") == "Regular Season"
    assert validate_season_type("playoff") == "Playoffs"
    assert normalize_game_id("22400061") == "0022400061"
    path = dataset_path(
        tmp_path,
        "raw",
        "play-by-play",
        season="2024-25",
        season_type="Regular Season",
        game_id="22400061",
    )
    assert path == (
        tmp_path
        / "raw"
        / "play-by-play"
        / "2024_25"
        / "regular_season"
        / "play-by-play__0022400061.parquet"
    )
    assert metadata_path(path) == (
        tmp_path
        / "metadata"
        / "play-by-play"
        / "2024_25"
        / "regular_season"
        / "play-by-play__0022400061.metadata.json"
    )


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_dataframe_and_metadata_round_trip(tmp_path: Path, suffix: str) -> None:
    frame = pd.DataFrame(
        {
            "game_id": pd.Series(["0022400061"], dtype="string"),
            "player_id": pd.Series([2544], dtype="Int64"),
        }
    )
    path = tmp_path / f"sample{suffix}"
    metadata = build_metadata(
        dataset="sample",
        source="unit-test",
        frame=frame,
        season="2024-25",
        season_type="Regular Season",
        request={"token": "must-not-leak", "plain": 1},
    )
    save_dataset(frame, path, metadata=metadata)
    loaded = load_cached_dataset(path, required_columns=["game_id", "player_id"])
    assert loaded is not None
    assert loaded.shape == (1, 2)
    sidecar = json.loads(metadata_path(path).read_text(encoding="utf-8"))
    assert sidecar["request"]["token"] == "<redacted>"
    assert sidecar["request"]["plain"] == 1
    assert len(sidecar["sha256"]) == 64


def test_cache_rejects_tampered_data_and_incomplete_metadata(tmp_path: Path) -> None:
    frame = pd.DataFrame({"value": [1]})
    path = tmp_path / "sample.csv"
    save_dataset(
        frame,
        path,
        metadata=build_metadata(dataset="sample", source="unit-test", frame=frame),
    )
    path.write_text("value\n2\n", encoding="utf-8")
    assert load_cached_dataset(path) is None

    save_dataset(
        frame,
        path,
        metadata=build_metadata(
            dataset="sample", source="unit-test", frame=frame, complete=False
        ),
    )
    assert load_cached_dataset(path) is None


def test_failed_atomic_write_leaves_no_destination_or_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "failure.parquet"

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    with pytest.raises(RuntimeError, match="serialization failed"):
        save_dataframe(pd.DataFrame({"a": [1]}), destination)
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_retry_retries_transient_timeout_and_uses_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise requests.Timeout("temporary")
        return "ok"

    result = request_with_retry(
        operation,
        config=RequestConfig(
            timeout=1, max_retries=2, backoff_factor=0.5, min_interval=0
        ),
        operation_name="test operation",
        sleep=sleeps.append,
        pacer=_no_wait_pacer(),
    )
    assert result == "ok"
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


def test_retry_honors_retry_after_and_does_not_retry_404() -> None:
    response = requests.Response()
    response.status_code = 429
    response.headers["Retry-After"] = "4"
    error = requests.HTTPError("rate limited", response=response)
    attempts = 0
    sleeps: list[float] = []

    def rate_limited() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise error
        return "ok"

    assert (
        request_with_retry(
            rate_limited,
            config=RequestConfig(max_retries=1, backoff_factor=0.1, min_interval=0),
            operation_name="rate limited",
            sleep=sleeps.append,
            pacer=_no_wait_pacer(),
        )
        == "ok"
    )
    assert sleeps == [4.0]

    not_found_response = requests.Response()
    not_found_response.status_code = 404
    not_found = requests.HTTPError("not found", response=not_found_response)
    permanent_attempts = 0

    def permanent() -> None:
        nonlocal permanent_attempts
        permanent_attempts += 1
        raise not_found

    with pytest.raises(requests.HTTPError):
        request_with_retry(
            permanent,
            config=RequestConfig(max_retries=3, min_interval=0),
            operation_name="not found",
            sleep=lambda _: None,
            pacer=_no_wait_pacer(),
        )
    assert permanent_attempts == 1


def test_retry_exhaustion_wraps_transient_failure() -> None:
    attempts = 0

    def fail() -> None:
        nonlocal attempts
        attempts += 1
        raise requests.ConnectionError("offline")

    with pytest.raises(CollectionError, match="after 2 attempt"):
        request_with_retry(
            fail,
            config=RequestConfig(max_retries=1, backoff_factor=0, min_interval=0),
            operation_name="offline operation",
            sleep=lambda _: None,
            pacer=_no_wait_pacer(),
        )
    assert attempts == 2

