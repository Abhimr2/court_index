# Phase 5 walkthrough

Phase 5 tracks player ability as games arrive. The [architecture](phase5_architecture.md) gives the equations. The [validation report](phase5_validation_report.md) records the actual test and benchmark results. All generated examples below use fictional players and scores. The current real NBA cache cannot support a genuine Phase 5 run.

## Run the synthetic pipeline

From the repository root, use the environment from the [setup guide](../README.md#setup). The following example starts from the existing synthetic Phase 4 run. On a fresh checkout, follow the [Phase 4 walkthrough](phase4_walkthrough.md#run-the-fictional-example) first and use the `model_dir` it prints for `P4`.

```bash
source .venv/bin/activate
export P4=models/phase4/synthetic/20261229T211618011698Z
python train_dynamic.py --synthetic --phase4-dir "$P4" --seed 43
```

The JSON summary includes `checkpoint_dir`, `complete`, `selected` and `test_metrics`. Keep the checkpoint directory path for the examples below. A new run writes under `models/phase5/synthetic/` by default. Use `--output-dir` to choose a different base directory outside the raw and processed data trees.

### Follow the dates

The saved Phase 4 prior and possession seeds reproduce the initial evidence. The Phase 5 seed controls a new continuation with changing offensive and defensive effects, a returning player after a long absence and a test-period debut. The simulated effects generate scores independently of the Kalman forecasts.

| Stage | Inclusive dates | Possessions | What becomes available |
|---|---|---:|---|
| Phase 4 posterior | Through 2024-11-12 | 9,600 | Starting state for 35 players |
| Phase 5 development | 2024-11-13 to 2024-11-18 | 2,400 | Six earlier Phase 4 test dates and one additional player |
| Phase 5 validation | 2024-11-27 to 2025-01-11 | 2,400 | Six new dates for selecting hyperparameters |
| Phase 5 held-out test | 2025-01-20 to 2025-03-06 | 2,400 | Six new dates for final comparison and a second debut |

The initial 9,600 possessions are already represented by the saved posterior. Only the next 7,200 enter Phase 5 updates. The final state contains 16,800 processed possession identifiers and 37 players. The complete example has 19 snapshots, including the initial date. Players first appear in the history on their debut, giving 689 player-date rows.

A historical snapshot uses the information available when it was produced. Before the last validation date, the reporting path uses the prespecified daily process variances 0.02 and 0.01, Phase 4 observation noise and both adjustment strengths set to one. At the validation cutoff the selected full model is reconstructed from the same Phase 4 starting state through validation. A change at that boundary can reflect parameter selection as well as game evidence. The test sequence then proceeds with those parameters fixed.

## Understand and configure tuning

The default search crosses two offensive and two defensive daily process variances, two observation noise values and three strengths per adjustment. Each candidate's filter incorporates development rows before its validation predictions. The search evaluates 72 configurations. The four groups have separate validation winners. The stored trajectory uses the full model. A held-out comparison with the other groups cannot change the winner.

| Axis | Default values |
|---|---|
| `offensive_process_variance` | 0 and 0.02 |
| `defensive_process_variance` | 0 and 0.01 |
| `noise_variance` | 0.8 and 1.0 times Phase 4 observation variance |
| `aging_strength` | 0, 0.5 and 1 |
| `inactivity_strength` | 0, 0.5 and 1 |

For a small software check, save the following JSON as `grid.json`. Each adjustment axis needs both zero and a positive value to represent all four groups. A custom noise grid contains **absolute variances** in squared points-per-100 units.

```json
{
  "offensive_process_variance": [0.02],
  "defensive_process_variance": [0.01],
  "noise_variance": [7400.0],
  "aging_strength": [0.0, 1.0],
  "inactivity_strength": [0.0, 1.0]
}
```

```bash
python train_dynamic.py --synthetic --phase4-dir "$P4" --grid grid.json
```

The original `python dynamic_model.py` demonstration still exercises the small 64-configuration grid on one player's three offense-only observations. Its scores cannot identify defensive process variance. The first tied setting is selected. Keep those small-example noise values separate from the possession-scale experiment.

## Stop and resume

This example saves a checkpoint after two held-out dates. Copy the returned `checkpoint_dir` into `PARTIAL`.

```bash
python train_dynamic.py --synthetic --phase4-dir "$P4" --seed 43 --stop-after 2
PARTIAL="models/phase5/synthetic/REPLACE_WITH_PARTIAL_RUN_ID"
python train_dynamic.py --synthetic --phase4-dir "$P4" --seed 43 --resume "$PARTIAL"
```

Use the same Phase 4 bundle and, where applicable, the same real inputs. Omitted seeds and grids are recovered from the checkpoint. Resume validates the source, periods, grid, entrant variance, roster, intercept, processed identifiers and scored dates. It continues after the saved date without repeating model selection. A partial run has `complete=false` and leaves final test metrics empty. The CLI builds the five comparison trajectories separately when all test dates are complete. The full model resumes from its saved state. Resuming a complete checkpoint returns its existing summary.

`--stop-after N` limits this invocation to N additional held-out dates. A fresh run with `--stop-after 0` stops at the end of validation. For positive N, `--checkpoint-every N` on a fresh run saves at the validation cutoff and at intervals of N test dates. Its default of zero writes the final or explicitly stopped checkpoint. Each write creates a separate run directory. If an interruption occurs, resume from the latest fully written checkpoint. Without an earlier checkpoint, repeat the run from Phase 4. Keep the four files in each checkpoint together.

## Read a checkpoint

| File | Contents |
|---|---|
| `metadata.json` | Run and model versions, season, as-of date, provenance, ordering, selected settings, evaluation metadata, processed count and checksums |
| `state.npz` | Raw mean, full covariance, raw intercept, exposure, ordered player IDs, processed IDs and last appearance dates |
| `history.parquet` | Centered, ranked player ratings for every recorded date |
| `history.metadata.json` | CourtIndex sidecar linking the dataset to its run, dimensions, scope and checksum |

Set `P5` to the completed directory printed by the CLI. The loader requires an explicit opt-in for synthetic artifacts. It checks provenance, file hashes, order and consistency between the raw final state and the reported history. The manifest nests `source`, `periods`, `grid`, `validation_scores`, `selected`, `test_records`, `test_metrics` and `complete` under `experiment`. Each test record contains a date, row and weight totals, and weighted error sums. Dynamic records also store weighted interval hits and widths.

```bash
export P5="models/phase5/synthetic/REPLACE_WITH_COMPLETED_RUN_ID"
```

```python
import os
import numpy as np
from dynamic_artifacts import load_checkpoint

state, history, meta = load_checkpoint(os.environ["P5"], synthetic=True)
print(meta["observation_date"], meta["processed_count"])
experiment = meta["experiment"]
print(experiment["selected"]["full"], experiment["test_metrics"])

latest = history.loc[history["date"] == state["date"]]
columns = ["player_id", "overall_rating", "total_rapm", "total_std",
           "lower_bound", "upper_bound", "sample_quality", "is_synthetic"]
print(latest.sort_values("rank")[columns].head())

player = int(latest.iloc[0]["player_id"])
trace = history.loc[history["player_id"] == player]
print(trace[["date", "offensive_rapm", "defensive_rapm", "overall_rating"]])
i = state["player_index"][player]
n = len(state["player_index"])
slots = [i, n + i]
raw_means = state["mean"][slots]
raw_covariance = state["covariance"][np.ix_(slots, slots)]
print(raw_means, raw_covariance)
```

`date` and `observation_date` indicate the inclusive post-update cutoff. `phase4_cutoff` identifies the original starting date. `player_index` is the stable within-run offset. Use `player_id` for joins and recalculate the defensive offset when the roster grows. The raw values in the last two lines differ from the table's exposure-centered values. For a centered summary use `report_state(state, state_to_dataframe)`.

The three `*_std` columns describe marginal posterior spread in RAPM units. `offensive_defensive_covariance` enters the total variance. `lower_bound` and `upper_bound` describe total player impact. Role-specific and total possession counts include Phase 4. Keep `sample_quality`, `model_version`, `dataset_provenance`, `rating_scale_version` and `is_synthetic` with any exported ratings.

## Make a forecast without updating

The following example extends the preceding Python session. Use the same exported `P4` path that generated the synthetic checkpoint. It forecasts seven days ahead with no scores or new appearances. These are projected fictional abilities. No checkpoint is modified.

```python
import pandas as pd
from dynamic_artifacts import report_state
from dynamic_inputs import load_dynamic_inputs
from dynamic_model import kalman_predict, state_to_dataframe

source = load_dynamic_inputs(
    os.environ["P4"], synthetic=True, seed=experiment["source"]["simulation_seed"]
)
assert source.source == experiment["source"]
params = experiment["selected"]["full"]
forecast = kalman_predict(
    state, state["date"] + pd.Timedelta(days=7),
    offensive_process_variance=params["offensive_process_variance"],
    defensive_process_variance=params["defensive_process_variance"],
    aging_strength=params["aging_strength"],
    inactivity_strength=params["inactivity_strength"],
    birth_dates=source.birth_dates,
)
projected = report_state(forecast, state_to_dataframe)
print(projected[["date", "player_id", "total_rapm", "total_std"]].head())
```

To predict scoring for known lineups, build a Phase 2 design aligned with `forecast["player_index"]`. Compute `H @ forecast["mean"] + forecast["intercept"]` before applying observations. In a projected summary, `date` is the forecast horizon and `observation_date` retains the last actual evidence cutoff. Only filtered states may be saved as checkpoints.

## Real-data prerequisites

The real command is a template for future use after a genuine Phase 4 run exists.

```bash
python train_dynamic.py --real --phase4-dir models/phase4/real/RUN_ID \
  --data-dir data --birth-dates data/processed/player-birth-dates/player-birth-dates.parquet
```

First assemble the [historical Phase 4 inputs](phase4_walkthrough.md#prepare-a-genuine-run). Real Phase 5 requires a verified real posterior, matching schedule and possession caches, a player directory, and at least three distinct eligible dates after the posterior cutoff. It reuses the same regular season. Three dates satisfy the software split only. Validation of aging and inactivity needs many independent seasons, appearances and absences, plus reliable dated birth records.

The optional birth-date cache uses `utils.save_dataset`, a `player-birth-dates` sidecar with `is_synthetic=False`, and one row per positive integer `player_id`. Supply `birth_date` and `available_date` as calendar dates. Only birthdays available by the Phase 4 cutoff are used. A missing birth date disables aging drift for that player. Omitting the file disables birthday-based drift for the real run. In that case an aging comparison cannot identify the adjustment. Appearances come from eligible lineups and are updated after each date's observations.

## Verify the implementation

```bash
python -m pytest -q
python benchmark_dynamic.py --players 100 --rows 1200 --block-size 64 --repeats 3
```

The default tests run offline. The benchmark measures median time for a single update, then measures peak traced allocations separately. It excludes preallocated inputs and native BLAS workspace. The dense reference is intentionally small. Use the [validation report](phase5_validation_report.md) for accuracy checks, timing and limitations.
