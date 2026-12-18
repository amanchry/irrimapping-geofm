# Archived: scoring with block-bootstrap confidence intervals and paired tests

Copies of the experiment scripts as they were on 2026-12-18, before the scoring was simplified. In these versions:

- every `run.py` writes `metrics.csv` with a 95% confidence interval per metric (`ci_low`, `ci_high`) from a
  block bootstrap: the 20 km blocks are resampled with replacement `N_BOOT = 1000` times (`BOOT_SEED = 2024`, the
  same draws in every experiment);
- `compare_experiments.py` also writes `paired_vs_<reference>.csv`: the difference of every run to a reference run on
  the same bootstrap draws, its 95% CI, a two-sided bootstrap p-value and the Holm-adjusted p-value;
- `E05_prithvi_strategies/report.py` writes the same paired tests between the E05 strategies (`paired.csv`);
- `report_figures.py` draws the confidence intervals as error bars.

The live scripts in `experiments/` now report plain scores only (macro-F1, overall accuracy, F1 / precision / recall
per class, computed once from all out-of-fold predictions). The training, prediction and out-of-fold predictions
are unchanged, so the bootstrap can be added back later from these files without re-running any model.

**To use one again:** copy it back to the same place under `experiments/` (the paths inside the scripts are
relative to that location; run from this archive folder they would point one level too deep).

References for the method: Künsch (1989) block bootstrap; Efron & Tibshirani (1993) percentile intervals;
Holm (1979) multiple-test correction.
