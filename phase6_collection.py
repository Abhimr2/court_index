from pathlib import Path
import shutil

import pyarrow.parquet as pq
import requests

from data_collection import (collect_advanced_stats, collect_player_game_logs,
                             collect_tracking_stats, collect_traditional_stats)
from lineup_collection import collect_game_ids
from main import TRACKING_DATASETS, _materialize_processed_player_data
from utils import (RequestConfig, _atomic_replace, build_metadata, dataset_path,
                   metadata_path, read_metadata, request_with_retry, sha256_file,
                   validate_metadata, validate_season, write_metadata)


REGULAR = "Regular Season"
SOURCE = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-stats-data/main/nba_stats"
ARCHIVES = {"possessions": "nba_possessions", "pbp": "nba_play_by_play"}


def source_path(root, season, name, layer="raw"):
    return dataset_path(root, layer, name, season=season, season_type=REGULAR, extension="parquet")


def checked_source(path, name):
    meta = read_metadata(metadata_path(path))
    validate_metadata(meta, expected_dataset=name, expected_sha256=sha256_file(path),
                      raise_on_error=True)
    return meta


def collect_archive(root, season, kind, *, refresh=False, config=None):
    year = int(validate_season(season)[:4]) + 1
    name = f"phase6-{kind}"
    url = f"{SOURCE}/{kind}/parquet/{ARCHIVES[kind]}_{year}.parquet"
    path = source_path(root, season, name)
    config = config or RequestConfig(timeout=90, min_interval=1)
    if not refresh and path.is_file():
        try:
            checked_source(path, name)
            return path
        except (OSError, ValueError):
            pass

    def fetch(temp):
        with requests.get(url, timeout=config.timeout, stream=True) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        table = pq.ParquetFile(temp)
        if not table.metadata.num_rows or not {"game_id", "season", "period"}.issubset(table.schema_arrow.names):
            raise ValueError(f"Invalid {name} parquet from {url}")

    request_with_retry(lambda: _atomic_replace(path, fetch), config=config,
                       operation_name=f"{season} {kind}")
    table = pq.ParquetFile(path)
    meta = build_metadata(dataset=name, source=url, season=season, season_type=REGULAR,
                          rows=table.metadata.num_rows, columns=table.schema_arrow.names,
                          sha256=sha256_file(path), request={"url": url},
                          notes="SportsDataverse hoopR CC BY 4.0. Original file includes other competitions. Filter by official schedule.")
    write_metadata(metadata_path(path), meta)
    return path


def collect_history(root, seasons, *, update=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    estimate = 0
    for season in seasons:
        if update and season == seasons[-1] or any(
            not source_path(root, season, f"phase6-{key}").exists() for key in ARCHIVES
        ):
            estimate += 80 * 1024 ** 2
    free = shutil.disk_usage(root).free
    print(f"Estimated collection space {estimate:,} bytes, free {free:,}", flush=True)
    if free < estimate:
        raise OSError("Insufficient disk space for collection")
    config = RequestConfig(timeout=90, min_interval=1)
    report = {}
    for season in seasons:
        refresh = update and season == seasons[-1]
        kwargs = dict(data_dir=root, refresh=refresh, request_config=config)
        status = report[season] = {"failed": {}, "optional": {}}
        try:
            schedule = collect_game_ids(season, **kwargs)
            status["games"] = len(schedule)
            _materialize_processed_player_data(
                collect_traditional_stats(season, **kwargs), collect_advanced_stats(season, **kwargs),
                collect_player_game_logs(season, **kwargs), season=season, season_type=REGULAR,
                data_dir=root)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            status["failed"]["nba_stats"] = str(exc)
        for kind in ARCHIVES:
            try:
                path = collect_archive(root, season, kind, refresh=refresh, config=config)
                status[kind] = sha256_file(path)
            except (OSError, RuntimeError, ValueError) as exc:
                status["failed"][kind] = str(exc)
        for dataset in TRACKING_DATASETS:
            try:
                status["optional"][dataset] = len(collect_tracking_stats(season, dataset, **kwargs))
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                status["optional"][dataset] = str(exc)
        print(season, status, flush=True)
        write_metadata(root / "metadata" / "phase6" / f"{season}.json", status)
    if any(row["failed"] for row in report.values()):
        raise RuntimeError("Required downloads failed. See data/metadata/phase6 and retry collection.")
    return report
