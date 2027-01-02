from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Sequence

import pandas as pd
from threadpoolctl import threadpool_limits

from dynamic_artifacts import load_checkpoint, report_state, save_checkpoint
from dynamic_evaluation import VARIANTS, _validated_grid, select_models, static_scores
from dynamic_inputs import load_dynamic_inputs
from dynamic_model import state_to_dataframe, summarize_scores, walk_forward
from utils import DEFAULT_DATA_DIR, read_metadata


def default_grid(noise):
    return {
        "offensive_process_variance": [0., .02],
        "defensive_process_variance": [0., .01],
        "noise_variance": [.8 * noise, noise],
        "aging_strength": [0., .5, 1.],
        "inactivity_strength": [0., .5, 1.],
    }


def _period(batches):
    return {
        "start": batches[0]["date"].date().isoformat(), "end": batches[-1]["date"].date().isoformat(),
        "dates": len(batches), "rows": sum(len(b["y"]) for b in batches),
    }


def _development(data, grid, options):
    selected, scores = select_models(data.initial, data.development, data.validation, grid, **options)
    earlier = data.development + data.validation
    fixed = {
        "offensive_process_variance": .02, "defensive_process_variance": .01,
        "noise_variance": data.phase4["noise_variance"], "aging_strength": 1., "inactivity_strength": 1.,
    }
    # Only the last validation cutoff can use the winner. Keep earlier snapshots as-of.
    _, history, _ = walk_forward(data.initial, earlier[:-1], history=True, intervals=False, **options, **fixed)
    state, _, _ = walk_forward(data.initial, earlier, intervals=False, **options, **selected["full"])
    history = pd.concat([history, report_state(state, state_to_dataframe)], ignore_index=True)
    return state, history, {
        "source": data.source, "grid": grid, "validation_scores": scores, "selected": selected,
        "selection": "minimum weighted validation RMSE within each variant, grid order breaks ties",
        "preselection_config": fixed, "entrant_variance": data.entrant_variance,
        "periods": {key: _period(getattr(data, key)) for key in ("development", "validation", "test")},
        "static_alphas": {k: data.phase4["searches"][k]["alpha"] for k in ("traditional", "varying")},
        "test_records": {"full": []}, "test_metrics": {}, "complete": False,
        "dependencies": {"python": platform.python_version(), **{
            k: version(k) for k in ("numpy", "pandas", "scipy", "pyarrow", "scikit-learn", "threadpoolctl")
        }},
        "note": ("Fictional development ratings and diagnostics only. No NBA accuracy or calibration evidence."
                 if state["is_synthetic"] else "Provisional dynamic estimates. Calibration requires independent history."),
    }


def _compare(data, meta, options):
    records = meta["test_records"]
    records.update(static_scores(
        data.evidence, data.initial, data.arrays, data.phase4, data.test,
        entrant_variance=data.entrant_variance,
    ))
    # Reconstruct comparison models independently of the live full-model checkpoint.
    for name in VARIANTS:
        if name != "full":
            _, _, records[name] = walk_forward(
                data.initial, data.development + data.validation + data.test,
                **options, **meta["selected"][name], score_from=data.test[0]["date"],
            )
    meta["test_metrics"] = {name: summarize_scores(log) for name, log in records.items()}
    meta["complete"] = True


def _resume(data, saved, grid):
    state, history, manifest = saved
    meta = manifest["experiment"]
    if (meta["source"] != data.source or grid != meta["grid"]
            or meta["entrant_variance"] != data.entrant_variance
            or any(meta["periods"][k] != _period(getattr(data, k)) for k in ("development", "validation", "test"))):
        raise ValueError("Checkpoint source, periods, entrant variance or search grid changed.")
    covered = data.development + data.validation
    done = [b for b in data.test if b["date"] <= state["date"]]
    expected = set(data.initial["processed_ids"])
    for batch in covered + done:
        expected.update(batch["observation_ids"])
    last = (covered + done)[-1]
    if (state["date"] != last["date"] or state["player_index"] != last["player_index"]
            or state["processed_ids"] != expected or state["intercept"] != data.initial["intercept"]
            or [r["date"] for r in meta["test_records"]["full"]] != [b["date"].date().isoformat() for b in done]
            or meta["complete"] != (len(done) == len(data.test))):
        raise ValueError("Checkpoint does not match the exact processed prefix.")
    return state, history, meta, len(done)


def _summary(directory, state, history, meta):
    return {
        "checkpoint_dir": str(Path(directory).resolve()), "complete": meta["complete"],
        "is_synthetic": state["is_synthetic"], "observation_date": state["date"].date().isoformat(),
        "processed_count": len(state["processed_ids"]), "history_rows": len(history),
        "players": len(state["player_index"]), "configurations": len(meta["validation_scores"]),
        "selected": meta["selected"], "test_metrics": meta["test_metrics"], "note": meta["note"],
    }


def train_dynamic(*, phase4_dir, synthetic, data_dir=DEFAULT_DATA_DIR, output_dir="models/phase5",
                  seed=None, birth_dates=None, grid=None, resume=None, stop_after=None, checkpoint_every=0):
    if not synthetic and seed is not None:
        raise ValueError("A simulation seed is only valid in synthetic mode.")
    for n in (checkpoint_every, stop_after):
        if n is not None and (type(n) is not int or n < 0):
            raise ValueError("Use a nonnegative number of test dates.")
    saved = load_checkpoint(resume, synthetic=synthetic) if resume is not None else None
    previous = saved[2]["experiment"] if saved else None
    if seed is None:
        seed = previous["source"]["simulation_seed"] if previous else 43
    data = load_dynamic_inputs(phase4_dir, synthetic=synthetic, data_dir=data_dir,
                               seed=seed, birth_dates=birth_dates)
    if grid is None:
        grid = previous["grid"] if previous else default_grid(data.phase4["noise_variance"])
    grid = _validated_grid(grid)
    options = {"birth_dates": data.birth_dates, "entrant_variance": data.entrant_variance}
    with threadpool_limits(limits=1, user_api="blas"):
        if saved:
            state, history, meta, cursor = _resume(data, saved, grid)
            if meta["complete"] or stop_after == 0:
                return _summary(resume, state, history, meta)
        else:
            state, history, meta = _development(data, grid, options)
            cursor = 0
        limit = len(data.test) if stop_after is None else min(len(data.test), cursor + stop_after)
        if cursor == limit or (checkpoint_every and not saved):
            directory = save_checkpoint(output_dir, state, history, {"experiment": meta})
        while cursor < limit:
            end = min(limit, cursor + (checkpoint_every or limit))
            state, chunk, records = walk_forward(
                state, data.test[cursor:end], history=True, **options, **meta["selected"]["full"],
            )
            history = pd.concat([history, chunk.loc[chunk.date > history.date.max()]], ignore_index=True)
            meta["test_records"]["full"].extend(records)
            cursor = end
            if cursor == len(data.test):
                _compare(data, meta, options)
            directory = save_checkpoint(output_dir, state, history, {"experiment": meta})
    return _summary(directory, state, history, meta)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CourtIndex Phase 5 from a verified Phase 4 snapshot offline.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Use fictional inputs and a simulated continuation")
    mode.add_argument("--real", action="store_true", help="Require a real Phase 4 run and matching possession caches")
    parser.add_argument("--phase4-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("models/phase5"))
    parser.add_argument("--seed", type=int, help="Synthetic continuation seed (default 43)")
    parser.add_argument("--birth-dates", type=Path, help="Verified real player-birth-dates cache")
    parser.add_argument("--grid", type=Path, help="JSON file with five search axes")
    parser.add_argument("--resume", type=Path, help="Verified Phase 5 checkpoint directory")
    parser.add_argument("--stop-after", type=int, help="Process at most this many additional test dates")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save every N test dates (0 saves only at stop)")
    args = vars(parser.parse_args(argv))
    args.pop("real")
    try:
        if args["grid"] is not None:
            args["grid"] = read_metadata(args["grid"])
        summary = train_dynamic(**args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ArithmeticError) as error:
        parser.exit(1, f"Dynamic training failed: {error}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
