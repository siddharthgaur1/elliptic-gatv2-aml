# Changelog

## [Unreleased]

Longer training and other graph models (2026-12-24, issue #3):

- Added GraphSAGE, edge dropout and neighbor sampling, and `scripts/run_graph_variants.py`, which compares them and longer training on the same split and seeds.
- **Corrected**: the README said the gap to Random Forest was not undertraining. It partly is: with patience 100 instead of 15, mean illicit-F1 goes from 0.234 to 0.353 for GCN and from 0.448 to 0.507 for the MLP. GraphSAGE reaches 0.521. GATv2 gains little (0.241 over two seeds, 300 epochs at most). Random Forest stays far ahead at 0.813.
- Edge dropout and neighbor sampling did not help beyond seed noise.

Baseline tests (2026-12-24):

- Added `tests/test_baselines.py`: the Random Forest trains on the fit and validation nodes only, is scored on the test nodes only, and saves what it returns.

Validation-split fix and retrain (2026-09-29):

- **Fixed**: the early-stopping validation slice sorted training nodes on `data.x[:, 0]`, assumed to be a standardized time step. PyG drops the time-step column; `x[:, 0]` is an anonymised feature (corr -0.026 with time), so validation was not temporal. The real time step is now read from the raw CSV into `data.time_step` (alignment asserted against PyG's masks); validation = steps 29-34.
- **Fixed**: the per-time-step F1 curve had the same bug (quantile bins over `x[:, 0]`); it now groups by real step.
- Retrained seeds 0-3. Seed-0 illicit-F1: MLP 0.6558 → 0.4825, GATv2 0.4266 → 0.2311, GCN 0.4088 → 0.2188. RF 0.8085 → 0.8167 is a scikit-learn version difference, not the fix (RF ignores the split; seeds 1-3 unchanged). Ranking unchanged: RF > MLP > graph models on every seed.

Portfolio nav link (2026-08-22):

- Added a link back to the portfolio index from the README.

Test coverage and docs pass (2026-08-08):

- Added `tests/test_data_split.py`, extracting the anti-leakage invariant (`temporal_val_split`) into a pure, network-free function so it could be tested directly.
- **Caught a real bug during extraction**: `val_fraction=0` triggered a numpy negative-slice inversion (`order[-0:]` is the whole array, `order[:-0]` is empty) that silently sent every training node to validation. Unreachable at the committed `val_fraction=0.15`, so published results are unaffected — now covered by a regression test.
- README documents the invariant and the bug explicitly ("The anti-leakage invariant, and the bug testing it caught").
- Fixed a README mechanism claim ("aggregation dilutes the illicit signal") that contradicted its own numbers — GATv2's recall is the *highest* of any model, which rules out dilution; the two GNNs fail for different reasons (GATv2 over-propagates, GCN dilutes), now documented separately.
- Added hero visual / social preview card.

Convergence rerun (2026-08-06):

- Retrained all models with `--epochs 800` and early stopping (patience 15). Every run now ends on early stopping rather than the epoch budget: GATv2 at 114 (best 99), GCN at 110 (best 95), MLP at 123 (best 108).
- **MLP improved**: illicit-F1 0.6417 → 0.6558, macro-F1 0.8091 → 0.8164. It was the only model the previous 100-epoch budget actually truncated.
- **GATv2 and GCN reproduce exactly** (0.4266 and 0.4088) — their previous best epochs, 99 and 95, were genuine optima rather than the budget running out. `results/models/gatv2.pt` is byte-identical across the two runs.
- Ranking unchanged: Random Forest 0.8085 > MLP 0.6558 > GATv2 0.4266 > GCN 0.4088. Fixing the truncation raised the *baseline*, so the graph models sit slightly further behind than before.
- Reproduce command updated to `--epochs 800`; the old `--epochs 100` no longer reproduces the committed numbers.

Baseline snapshot as of the portfolio hygiene pass (2026-08-04):

- GATv2/GCN/MLP/Random Forest benchmark on the Elliptic Bitcoin dataset, with committed results (`results/metrics.json`, `results/table.md`, per-model run logs and figures).
- Random Forest wins on illicit-F1 (0.8085) against every graph model — documented honestly rather than cherry-picked.
- Added `tests/test_evaluate.py` (previously zero test coverage): confusion matrix, per-time-step F1 binning, comparison table rounding, and Markdown table sort order — the functions that produce the Results table's numbers.
- Wired `pytest` into CI (previously ruff + training smoke tests only; new tests were never exercised).
