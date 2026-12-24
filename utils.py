"""Shared infrastructure for the CourtIndex Phase 1 data pipeline.

Collectors provide zero-argument callables for network operations; this module
handles pacing, bounded retries, deterministic paths, atomic writes, and cache
validation without knowing about a particular NBA endpoint.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, TypeVar

import pandas as pd
import requests


SCHEMA_VERSION = "1.0.0"
DEFAULT_DATA_DIR = Path("data")
VALID_LAYERS = frozenset({"raw", "processed", "metadata"})
VALID_SEASON_TYPES = ("Regular Season", "Playoffs")

_SEASON_PATTERN = re.compile(r"^(?P<start>\d{4})-(?P<end>\d{2})$")
_SAFE_PATH_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_CSV_DATASETS = frozenset({"players", "teams"})
_SENSITIVE_REQUEST_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "proxy",
    "secret",
    "token",
)

T = TypeVar("T")


class CollectionError(RuntimeError):
    """Raised after a transient collection operation exhausts its retries."""


class TransientRequestError(RuntimeError):
    """A provider failure that callers explicitly mark as safe to retry."""


@dataclass(frozen=True, slots=True)
class RequestConfig:
    """Network timeout, retry, backoff, and pacing settings.

    ``max_retries`` counts retries after the first attempt. For example,
    ``max_retries=3`` permits no more than four total attempts.
    """

    timeout: float = 30.0
    max_retries: int = 3
    backoff_factor: float = 1.0
    min_interval: float = 0.6

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")
        if not math.isfinite(self.backoff_factor) or self.backoff_factor < 0:
            raise ValueError("backoff_factor must be a non-negative finite number")
        if not math.isfinite(self.min_interval) or self.min_interval < 0:
            raise ValueError("min_interval must be a non-negative finite number")


class RequestPacer:
    """Serialize request starts within this Python process.

    A thread lock is sufficient for the Phase 1 single-process CLI and also
    prevents concurrent worker threads from starting requests too close
    together. This is deliberately not a distributed rate limiter.
    """

    def __init__(
        self,
        min_interval: float = 0.6,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not math.isfinite(min_interval) or min_interval < 0:
            raise ValueError("min_interval must be a non-negative finite number")
        self.min_interval = float(min_interval)
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._lock = threading.Lock()
        self._last_request_started: float | None = None

    def wait(self, min_interval: float | None = None) -> None:
        """Wait until a request may start, then reserve that start time."""

        interval = self.min_interval if min_interval is None else float(min_interval)
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("min_interval must be a non-negative finite number")

        with self._lock:
            now = self._clock()
            if self._last_request_started is not None:
                remaining = interval - (now - self._last_request_started)
                if remaining > 0:
                    self._sleep(remaining)
                    now = self._clock()
            self._last_request_started = now


_GLOBAL_PACER = RequestPacer()


def _is_transient_exception(error: BaseException) -> bool:
    if isinstance(error, (requests.Timeout, requests.ConnectionError, TransientRequestError)):
        return True
    if isinstance(error, requests.HTTPError):
        response = error.response
        return response is not None and (
            response.status_code in {408, 429} or 500 <= response.status_code < 600
        )
    return False


def _retry_after_seconds(error: BaseException) -> float | None:
    """Return a non-negative numeric Retry-After delay when one is supplied."""

    if not isinstance(error, requests.HTTPError) or error.response is None:
        return None
    value = error.response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        delay = float(value)
    except (TypeError, ValueError):
        return None
    return delay if math.isfinite(delay) and delay >= 0 else None


def request_with_retry(
    operation: Callable[[], T],
    *,
    config: RequestConfig,
    operation_name: str,
    sleep: Callable[[float], None] | None = None,
    pacer: RequestPacer | None = None,
) -> T:
    """Run a paced operation and retry only documented transient failures.

    Permanent HTTP 4xx responses, invalid arguments, and schema errors escape
    immediately. Exponential backoff is capped at 60 seconds; a provider's
    numeric ``Retry-After`` value may require a longer wait.
    """

    if not callable(operation):
        raise TypeError("operation must be callable")
    if not isinstance(config, RequestConfig):
        raise TypeError("config must be a RequestConfig")
    if not isinstance(operation_name, str) or not operation_name.strip():
        raise ValueError("operation_name must be a non-empty string")

    sleeper = sleep or time.sleep
    request_pacer = pacer or _GLOBAL_PACER
    attempts = config.max_retries + 1

    for attempt in range(1, attempts + 1):
        request_pacer.wait(config.min_interval)
        try:
            return operation()
        except Exception as error:
            if not _is_transient_exception(error):
                raise
            if attempt == attempts:
                raise CollectionError(
                    f"{operation_name} failed after {attempt} attempt(s): {error}"
                ) from error

            backoff = min(60.0, config.backoff_factor * (2 ** (attempt - 1)))
            retry_after = _retry_after_seconds(error)
            delay = max(backoff, retry_after or 0.0)
            logging.getLogger("court_index").warning(
                "%s failed transiently on attempt %d/%d; retrying in %.1fs",
                operation_name,
                attempt,
                attempts,
                delay,
            )
            if delay > 0:
                sleeper(delay)

    raise AssertionError("retry loop terminated unexpectedly")


def validate_season(season: str) -> str:
    """Return an NBA ``YYYY-YY`` season after validating its year rollover."""

    if not isinstance(season, str):
        raise ValueError("season must be a string in YYYY-YY form")
    match = _SEASON_PATTERN.fullmatch(season.strip())
    if not match:
        raise ValueError("season must use NBA YYYY-YY form, for example 2024-25")
    start = int(match.group("start"))
    end = int(match.group("end"))
    if end != (start + 1) % 100:
        raise ValueError(f"season {season!r} does not describe consecutive years")
    return f"{start:04d}-{end:02d}"


def validate_season_type(season_type: str) -> str:
    """Normalize supported spelling variants to an NBA season-type value."""

    if not isinstance(season_type, str):
        raise ValueError("season_type must be a string")
    key = re.sub(r"[\s_-]+", " ", season_type.strip()).casefold()
    aliases = {
        "regular season": "Regular Season",
        "playoff": "Playoffs",
        "playoffs": "Playoffs",
    }
    try:
        return aliases[key]
    except KeyError as error:
        allowed = ", ".join(VALID_SEASON_TYPES)
        raise ValueError(f"season_type must be one of: {allowed}") from error


def season_slug(season: str) -> str:
    return validate_season(season).replace("-", "_")


def season_type_slug(season_type: str) -> str:
    return validate_season_type(season_type).lower().replace(" ", "_")


def normalize_game_id(game_id: str | int) -> str:
    """Return a ten-character NBA game ID while preserving leading zeroes."""

    value = str(game_id).strip()
    if not value.isascii() or not value.isdigit() or len(value) > 10:
        raise ValueError("game_id must contain at most ten ASCII digits")
    return value.zfill(10)


def _validated_segment(value: str, *, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_PATH_SEGMENT.fullmatch(value):
        raise ValueError(f"{name} must contain only letters, digits, '_' or '-'")
    return value


def _default_extension(layer: str, dataset: str) -> str:
    if layer == "metadata":
        return "metadata.json"
    return "csv" if dataset in _CSV_DATASETS else "parquet"


def dataset_path(
    data_dir: str | os.PathLike[str],
    layer: str,
    dataset: str,
    *,
    season: str | None = None,
    season_type: str | None = None,
    game_id: str | int | None = None,
    extension: str | None = None,
) -> Path:
    """Build a deterministic data or metadata path without creating it."""

    if layer not in VALID_LAYERS:
        allowed = ", ".join(sorted(VALID_LAYERS))
        raise ValueError(f"layer must be one of: {allowed}")
    dataset_name = _validated_segment(dataset, name="dataset")
    if (season is None) != (season_type is None):
        raise ValueError("season and season_type must be supplied together")
    if game_id is not None and season is None:
        raise ValueError("game_id paths require season and season_type")

    directory = Path(data_dir) / layer / dataset_name
    if season is not None and season_type is not None:
        directory /= season_slug(season)
        directory /= season_type_slug(season_type)

    file_stem = dataset_name
    if game_id is not None:
        file_stem += f"__{normalize_game_id(game_id)}"

    suffix = (extension or _default_extension(layer, dataset_name)).lstrip(".")
    if not suffix or any(character in suffix for character in ("/", "\\")):
        raise ValueError("extension must be a filename extension, not a path")
    return directory / f"{file_stem}.{suffix}"


def metadata_path(data_path: str | os.PathLike[str]) -> Path:
    """Return the architecture-defined metadata sidecar for a data path."""

    path = Path(data_path)
    if path.name.endswith(".metadata.json"):
        return path

    parts = list(path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] in {"raw", "processed"}:
            parts[index] = "metadata"
            return Path(*parts[:-1], f"{path.stem}.metadata.json")
    return path.with_name(f"{path.stem}.metadata.json")


def ensure_data_directories(data_dir: str | os.PathLike[str] = DEFAULT_DATA_DIR) -> None:
    """Create the three approved storage layers."""

    root = Path(data_dir)
    for layer in sorted(VALID_LAYERS):
        (root / layer).mkdir(parents=True, exist_ok=True)


def _atomic_replace(path: Path, writer: Callable[[Path], None]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=path.suffix,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        writer(temporary_path)
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def save_dataframe(frame: pd.DataFrame, path: str | os.PathLike[str]) -> Path:
    """Atomically save a DataFrame as CSV or Parquet based on its suffix."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    destination = Path(path)
    suffix = destination.suffix.casefold()
    if suffix == ".csv":
        return _atomic_replace(
            destination,
            lambda temporary: frame.to_csv(temporary, index=False, lineterminator="\n"),
        )
    if suffix in {".parquet", ".pq"}:
        return _atomic_replace(
            destination,
            lambda temporary: frame.to_parquet(temporary, index=False),
        )
    raise ValueError("DataFrame path must end in .csv, .parquet, or .pq")


def load_dataframe(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Load a CSV or Parquet DataFrame from disk."""

    source = Path(path)
    suffix = source.suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    raise ValueError("DataFrame path must end in .csv, .parquet, or .pq")


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("metadata datetimes must be timezone-aware")
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _write_json_atomic(path: Path, payload: Any) -> Path:
    serialized = json.dumps(
        payload,
        default=_json_default,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"

    def writer(temporary: Path) -> None:
        temporary.write_text(serialized, encoding="utf-8")

    return _atomic_replace(path, writer)


def write_metadata(path: str | os.PathLike[str], metadata: Mapping[str, Any]) -> Path:
    """Atomically write a JSON metadata object to the exact path supplied."""

    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    return _write_json_atomic(Path(path), dict(metadata))


def read_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a JSON metadata object and reject non-object documents."""

    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("metadata JSON must contain an object")
    return value


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _redact_request(value: Any, *, key: str = "") -> Any:
    normalized_key = key.casefold().replace("-", "_")
    if any(part in normalized_key for part in _SENSITIVE_REQUEST_PARTS):
        return "<redacted>"
    if isinstance(value, Mapping):
        return {
            str(child_key): _redact_request(child, key=str(child_key))
            for child_key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_request(child) for child in value]
    return value


def _utc_timestamp(value: datetime | str | None) -> str:
    if value is None:
        parsed = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("retrieved_at must be an ISO-8601 timestamp") from error
    else:
        raise ValueError("retrieved_at must be a datetime, ISO string, or None")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("retrieved_at must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_metadata(
    *,
    dataset: str,
    source: str,
    frame: pd.DataFrame | None = None,
    season: str | None = None,
    season_type: str | None = None,
    complete: bool = True,
    request: Mapping[str, Any] | None = None,
    notes: str | Iterable[str] | None = None,
    retrieved_at: datetime | str | None = None,
    sha256: str | None = None,
    rows: int | None = None,
    columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build metadata using the required Phase 1 fields."""

    dataset_name = _validated_segment(dataset, name="dataset")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    if (season is None) != (season_type is None):
        raise ValueError("season and season_type must be supplied together")
    canonical_season = validate_season(season) if season is not None else None
    canonical_type = validate_season_type(season_type) if season_type is not None else None
    if not isinstance(complete, bool):
        raise ValueError("complete must be a boolean")

    if frame is not None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        measured_rows = len(frame)
        measured_columns = [str(column) for column in frame.columns]
    else:
        measured_rows = 0 if rows is None else rows
        measured_columns = [] if columns is None else [str(column) for column in columns]
    if isinstance(measured_rows, bool) or not isinstance(measured_rows, int) or measured_rows < 0:
        raise ValueError("rows must be a non-negative integer")

    if notes is None:
        note_list: list[str] = []
    elif isinstance(notes, str):
        note_list = [notes]
    else:
        note_list = [str(note) for note in notes]

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_name,
        "source": source.strip(),
        "retrieved_at": _utc_timestamp(retrieved_at),
        "season": canonical_season,
        "season_type": canonical_type,
        "rows": measured_rows,
        "columns": measured_columns,
        "complete": complete,
        "request": _redact_request(dict(request or {})),
        "sha256": sha256,
        "notes": note_list,
    }


_REQUIRED_METADATA_FIELDS = frozenset(
    {
        "schema_version",
        "dataset",
        "source",
        "retrieved_at",
        "season",
        "season_type",
        "rows",
        "columns",
        "complete",
        "request",
        "sha256",
        "notes",
    }
)


def _metadata_errors(
    metadata: Mapping[str, Any],
    *,
    expected_dataset: str | None,
    expected_sha256: str | None,
    require_complete: bool,
) -> list[str]:
    errors: list[str] = []
    missing = sorted(_REQUIRED_METADATA_FIELDS - metadata.keys())
    if missing:
        errors.append(f"missing fields: {', '.join(missing)}")
        return errors
    if metadata["schema_version"] != SCHEMA_VERSION:
        errors.append("schema_version does not match")
    try:
        dataset_name = _validated_segment(metadata["dataset"], name="dataset")
    except (TypeError, ValueError) as error:
        errors.append(str(error))
        dataset_name = None
    if expected_dataset is not None and dataset_name != expected_dataset:
        errors.append("dataset does not match")
    if not isinstance(metadata["source"], str) or not metadata["source"].strip():
        errors.append("source is invalid")
    try:
        _utc_timestamp(metadata["retrieved_at"])
    except ValueError:
        errors.append("retrieved_at is invalid")
    if (metadata["season"] is None) != (metadata["season_type"] is None):
        errors.append("season and season_type must both be null or both be present")
    elif metadata["season"] is not None:
        try:
            validate_season(metadata["season"])
            validate_season_type(metadata["season_type"])
        except ValueError as error:
            errors.append(str(error))
    rows = metadata["rows"]
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        errors.append("rows is invalid")
    columns = metadata["columns"]
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        errors.append("columns is invalid")
    if not isinstance(metadata["complete"], bool):
        errors.append("complete is invalid")
    elif require_complete and not metadata["complete"]:
        errors.append("collection is incomplete")
    if not isinstance(metadata["request"], dict):
        errors.append("request is invalid")
    digest = metadata["sha256"]
    if not isinstance(digest, str) or not _HEX_DIGEST.fullmatch(digest):
        errors.append("sha256 is invalid")
    if expected_sha256 is not None and digest != expected_sha256:
        errors.append("sha256 does not match")
    if not isinstance(metadata["notes"], list):
        errors.append("notes is invalid")
    return errors


def validate_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_dataset: str | None = None,
    expected_sha256: str | None = None,
    require_complete: bool = True,
    raise_on_error: bool = False,
) -> bool:
    """Return whether metadata is cache-safe, optionally raising with details."""

    if not isinstance(metadata, Mapping):
        if raise_on_error:
            raise ValueError("metadata must be a mapping")
        return False
    errors = _metadata_errors(
        metadata,
        expected_dataset=expected_dataset,
        expected_sha256=expected_sha256,
        require_complete=require_complete,
    )
    if errors and raise_on_error:
        raise ValueError("invalid metadata: " + "; ".join(errors))
    return not errors


def save_dataset(
    frame: pd.DataFrame,
    path: str | os.PathLike[str],
    *,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically save data, then write a measured metadata sidecar."""

    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    destination = save_dataframe(frame, path)
    measured = dict(metadata)
    measured["rows"] = len(frame)
    measured["columns"] = [str(column) for column in frame.columns]
    measured["sha256"] = sha256_file(destination)
    validate_metadata(measured, require_complete=False, raise_on_error=True)
    write_metadata(metadata_path(destination), measured)
    return destination


def load_cached_dataset(
    path: str | os.PathLike[str],
    *,
    required_columns: Iterable[str] | None = None,
) -> pd.DataFrame | None:
    """Load a dataset only when its file and metadata form a valid cache entry."""

    source = Path(path)
    sidecar = metadata_path(source)
    if not source.is_file() or not sidecar.is_file():
        return None
    try:
        metadata = read_metadata(sidecar)
        digest = sha256_file(source)
        if not validate_metadata(metadata, expected_sha256=digest):
            return None
        frame = load_dataframe(source)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None

    required = set(required_columns or ())
    if not required.issubset(frame.columns):
        return None
    if metadata["rows"] != len(frame):
        return None
    if metadata["columns"] != [str(column) for column in frame.columns]:
        return None
    return frame


def configure_logging(
    level: str | int = "INFO",
    *,
    log_file: str | os.PathLike[str] | None = None,
) -> logging.Logger:
    """Configure and return the project logger without duplicating handlers."""

    logger = logging.getLogger("court_index")
    try:
        numeric_level = logging._nameToLevel[level.upper()] if isinstance(level, str) else int(level)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid log level: {level!r}") from error
    if not isinstance(numeric_level, int) or numeric_level <= 0:
        raise ValueError(f"invalid log level: {level!r}")

    logger.setLevel(numeric_level)
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_court_index_handler", False):
            logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler._court_index_handler = True  # type: ignore[attr-defined]
    logger.addHandler(stream_handler)

    if log_file is not None:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler._court_index_handler = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
    return logger
