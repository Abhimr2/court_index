# From a possession to a CourtIndex rating

Start with a play. On November 12, 2024, Jalen Johnson made a three for Atlanta against Boston with 10:35 left in the first quarter. Keaton Wallace assisted. The score changed by three. How much credit should each of the ten players get?

Traditional plus-minus gives all five Atlanta players +3 on that play and all five Boston players −3. Over a game it sums the scoring margin while each player was on the floor. A teammate can share the same plus-minus just by playing the same minutes. Regularized adjusted plus-minus (RAPM) looks across many different lineups and estimates which player combinations tend to score more or allow less. It needs lineup changes to separate teammates. One shot cannot answer the credit question.

The numbers below come from a **four-game software check**. Every player in that run has insufficient data for a credible season rating.

## 1. Run the program and find the files

From the repository root, use the environment described in the [README](../README.md).

```bash
source .venv/bin/activate
python train.py --season 2024-25
```

The terminal prints a short JSON object. Look at `run_mode`, `eligible_games`, `filter` and `selection_method` before opening the paths under `ratings_path` and `model_path`. You can read the CSV as one record per player. The JSON contains the exact models that produced the results.

| Where to look | What to learn |
|---|---|
| `train.py` | How a command calls smaller functions in order and writes the outputs |
| `matrix_builder.py` | How the original matrix builder turns a table into sparse numeric rows |
| `rapm.py` | How a ridge model fits effects, counts possessions and saves its parameters |
| `evaluation.py` | How to test a model on games that happened later |
| `rating_engine.py` | How to display continuous impact as an integer and break ties |
| `requirements.txt` | Which versions of SciPy and scikit-learn supply the matrix and model |
| `tests/test_matrix_builder.py` and `tests/test_rapm.py` | Examples of valid rows, malformed input, coefficient signs and known synthetic effects |
| `tests/test_evaluation.py` and `tests/test_rating_engine.py` | Examples of leakage prevention, benchmarks, interpolation and ranking |
| `tests/test_train.py` | How to build a temporary cache, run the command and verify its outputs |
| [Architecture](phase2_architecture.md) and [validation report](phase2_validation_report.md) | The precise rules and the evidence from running them |

Read the functions in the order below. Line numbers refer to this implementation. Function names give you a stable place to search as files change.

## 2. Load a table and decide which rows to trust

In `train.py`, `build_parser` and `main` turn command-line flags into arguments for `run_training`. Running a Python file sets its `__name__` to `"__main__"`. The guard at the bottom lets a test import the functions without starting a training job.

- **Lines 48–132** contain `_read_cache` and `load_possessions`. A DataFrame is a table with named columns. Each cached table has a JSON sidecar with its expected columns, row count, season and a file checksum. A changed file will fail that check. Per-game files take priority over duplicate copies in the season table. This avoided counting 415 rows twice.
- **Lines 133–176** contain `_check_schedule` and `_player_directory`. The first compares eligible games with a cached schedule if available. The second makes an ID-to-name lookup. Names can repeat or change. IDs let you join tables without guessing.
- **Lines 239–323** contain `run_training`. Follow the variables `raw`, `frame`, `bundle` and `ratings`. They hold the original table, the eligible rows, the saved model information and the final player table.

In `matrix_builder.py`, `filter_possessions` first checks for repeated keys. A single possession can have several observations if someone substitutes partway through. Imagine one row with a free throw and another row with the final lineup. Filtering out the first row too early could make the last lineup look responsible for the entire play. The function counts every segment first and removes the whole ambiguous possession.

Next, the nested `exclude` function records the first reason for each failed row. The helper `_lineup_array` sorts the ten IDs within each row just for comparison. If two neighboring IDs match, the lineup is invalid. The original slot order still says who played offense and defense. The function also checks the source flag, teams, date, points and possession count. A missed shot that ends a possession is useful evidence. Zero points stay in the data.

Of 911 cached observations, 225 belonged to 110 multi-row possessions. Another 14 failed Phase 1 checks. That left 672 complete possessions, including 332 scoreless ones. The exclusion summary lives in `frame.attrs["exclusions"]` and the bundle's `coverage.filter`.

## 3. Encode Johnson's three as numbers

The cached row is `0022400001:o7`, possession `0022400001:p7`. It has three points and one possession. The offensive lineup was Capela, Johnson, Daniels, Wallace and Risacher. Boston defended with Horford, Holiday, Brown, Tatum and White.

In `matrix_builder.py` lines 115–177, four short functions give the model its inputs.

1. `create_player_index` creates a dictionary. It sorts the unique IDs and assigns positions starting at zero. In the four-game descriptive fit, Johnson's ID `1630552` maps to position `54`. The position belongs to this particular fit.
2. `build_design_matrix` converts the ten IDs to column numbers. The first `N` columns describe offense. The line `cols[:, 5:] += num_players` moves the last five slots into the defense block. With 71 indexed players, Johnson's defensive column would be `54 + 71 = 125` on a later Boston possession.
3. `build_target_vector` calculates `100 × points / possessions`. This play has target `300`. This expresses a three-point outcome in the same units as every other row.
4. `build_sample_weights` returns the number of possessions represented by each row. This one has weight `1`. A row summarizing four possessions would carry four times the weight in the underlying fit. The current filter admits only complete single possessions.

The descriptive matrix has 672 rows and 142 columns. Here is the entire nonzero part of this one row.

| Values | Zero-based column numbers |
|---|---|
| Five +1 entries | 12, 54, 59, 60, 64 |
| Five −1 entries | 73, 77, 95, 98, 100 |

All remaining entries are zero. SciPy builds the matrix from row numbers, column numbers and values in coordinate format (COO), then converts it to compressed sparse row format (CSR). This keeps 6,720 occupied slots for all 672 rows. To see a small enough matrix to print in full, run `python matrix_builder.py`.

## 4. Fit effects and understand the signs

In `rapm.py` lines 46–114, `_design` checks that each row has exactly five positive offense entries, five negative defense entries and no player on both sides. `train_rapm` passes the matrix, targets and weights to scikit-learn's `Ridge.fit`. Think of it as choosing one baseline and two numbers per player.

```text
predicted scoring rate = baseline + five offense effects − five defense effects
```

For each row, subtract the prediction from what actually happened. Square that error so positive and negative errors cannot cancel. Multiply by the row's weight and add the errors across all rows. Ridge also charges a penalty proportional to the sum of squared player effects. The solver finds the numbers that make the combined cost as small as possible.

The penalty strength is called `alpha`. With little lineup variety, many sets of numbers can fit the same outcomes. Increasing alpha makes extreme estimates more expensive. That can help on new games, though too much shrinkage can hide real differences.

The `@` operator performs a matrix product. `matrix.T @ weights` adds up the exposure in each column. Defensive entries are negative, so the code flips the sign of the **counts**. A positive defensive **effect** already reduces the opponent's prediction. Flipping it again would reward allowing more points.

`_center` moves the possession-weighted average effect in each role to zero. Think of moving the zero mark on a ruler. The intercept moves too, so the prediction for every training row stays the same. The original numbers remain available in `raw_coef_` and `raw_intercept_`. Players with no observations in a role get zero for that role.

## 5. Keep tomorrow's answers out of today's model

In `evaluation.py`, `chronological_split` groups by game date, counts games and finds cutoffs near 60% and 80%. Whole dates stay together. The four-game cache makes the split uneven.

| Partition | Games | Eligible possessions | Job |
|---|---:|---:|---|
| October 22, training | 2 | 314 | Learn the player effects |
| October 23, validation | 1 | 184 | Compare alpha values |
| November 12, test | 1 | 174 | Measure prediction errors once selection is over |

`_select_model` tries 1, 10, 100, 1,000 and 10,000. It chooses the lowest validation root mean squared error (RMSE), with a bounded search beyond an edge on larger samples. All 21 validation players were new here. `_prediction_matrix` gives them temporary columns and `_predict` pads both coefficient blocks with zeros. Every candidate therefore predicted the same training average. The recorded 1,000 is a **fallback**. These games could not distinguish between penalties.

`evaluate_rapm` compares the selected training model with the training average and `_unadjusted_effects`, which uses each player's on-court points scored minus points allowed per 100. The latter includes the influence of teammates. `_test_metrics` evaluates both individual possessions and each team's eligible scoring rate in a game. MAE is the typical absolute miss. RMSE penalizes large misses more. Negative R² means the model had more squared error than a constant set to the test sample's own mean. That test mean is only a yardstick for R².

`_stability` refits after adding validation dates and compares the earlier players. Here none played in the validation game, so small changes say little about reliability.

## 6. Follow the prediction into the export

For Johnson's play, the training model knew Boston's five defenders and none of Atlanta's five offensive players. Its baseline was 122.6115 and it predicted **123.2395 per 100**. This is the prediction used to measure held-out error. No outcome from November 12 helped fit it.

Only after evaluation, `train._fit_and_evaluate` fits again on all four games. This descriptive fit includes the play itself. Its lineup arithmetic is approximately

```text
115.922619 − 0.427206 + 1.736040 = 117.231453 points per 100
```

Using the full-precision numbers gives 117.2315 rounded to four decimals, or about 1.17 expected points for that lineup on one possession. The actual outcome was three. These two fits answer different questions, so their player dictionaries and coefficients must stay paired.

`extract_offensive_impact` and `extract_defensive_impact` read the appropriate halves of the coefficient array. `calculate_total_impact` adds each player's two numbers. `player_results` attaches counts and sample flags. Johnson had 74 eligible possessions on each side. Across the descriptive fit his effects were approximately `+0.3416` on offense and `+0.4880` on defense, giving `+0.8296` total. The model cannot assign that total to one shot.

In `rating_engine.py`, `impact_to_overall` locates the two surrounding anchors. Zero maps to 78 and +2 maps to 85. A total of 0.8296 is 41.48% of the way from 0 to 2, so the display value is `78 + 0.4148 × 7 = 80.9036`, rounded to **81**. This is an example of the provisional scale. The row is flagged `insufficient_data`. Half points round upward and endpoints cap the scale at 40 and 99.

`generate_player_ratings` keeps the original estimates. `rank_players` sorts by the unrounded total and then by player ID to break an exact tie. `train._ratings_table` attaches names and orders columns. The CSV is easy to inspect. The JSON carries more detail so programs can reproduce predictions.

## 7. Reload the saved models

`model_to_dict` converts model arrays and settings into JSON-compatible values. `model_from_dict` restores the integer IDs and verifies the centering arithmetic. After the four-game smoke run, paste this into Python from the repository root.

```python
from pathlib import Path

from evaluation import predict_rapm
from matrix_builder import build_design_matrix, filter_possessions
from rapm import model_from_dict
from train import load_possessions
from utils import read_metadata

root = Path("data")
bundle = read_metadata(
    root / "metadata/rapm-model-smoke/2024_25/regular_season/rapm-model-smoke.json"
)
raw, _ = load_possessions(root, "2024-25", "Regular Season")
eligible = filter_possessions(raw)
play = eligible.loc[eligible["observation_id"] == "0022400001:o7"]
assert len(play) == 1
for key in ("held_out_model", "descriptive_model"):
    model, index = model_from_dict(bundle[key])
    print(key, round(predict_rapm(model, index, play)[0], 4))

row = build_design_matrix(play, index)  # Last fit in the loop is descriptive.
print(row.shape, row.indices.tolist())
```

The two predictions should be `123.2395` and `117.2315` for this exact cache. The last line prints `(1, 142)` and the ten column numbers above. A later collection changes the fitted data, so use the model path printed by your run and expect different results. A run with fewer than three dates has no held-out model.

## 8. Test and debug

```bash
python train.py --help
python train.py --season 2024-25 --data-dir data --alpha 1000 --smoke-test
python -m pytest -q
python -m pytest -q tests/test_matrix_builder.py tests/test_rapm.py
python -m pytest -x -vv tests/test_train.py
```

| Symptom | First thing to inspect |
|---|---|
| No possession cache | Confirm `--data-dir`, season and season type. A small collection uses `python main.py --season 2024-25 --dataset possessions --limit-games 5` and may contact NBA services. |
| Cache validation failed | Compare the named file with its sidecar. Rebuild the affected game through `main.py` if damaged. Avoid hand-editing a checksum. |
| No eligible rows | Read the reported reasons. Inspect all segments sharing a possession ID and check the player directory. |
| Wrong sign or unexpected prediction | Print `row.indices` and `row.data`. Check the defensive offset and confirm the index came from the same saved fit. |
| Ratings barely move or all candidates tie | Check `evaluation.splits`, unseen slots, role exposures and the alpha search. Small samples tell you little about player quality. |

The main software engineering ideas are **contracts** (what each function accepts and returns), **separation of concerns** (a rating change does not change the regression), **data structures** (dictionaries and sparse matrices), **determinism** (stable indexing and tie breaks), and **testing** (small examples with known answers plus a complete temporary training run). A useful debugging habit is to change one thing at a time. For example, changing only the test scores should change the test errors while leaving the fitted training coefficients and selected alpha alone.
