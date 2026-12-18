"""
compare_experiments.py  —  one table of all finished pixel-wise runs, with the difference to the reference runs
==============================================================================================================

What it does
------------
Collects every run of E01-E04 with results in experiments/E0*/results/<region>/<run>/ (oof_predictions.parquet;
E05 is compared within itself by experiments/E05_prithvi_strategies/report.py), checks that all runs of a region
were scored on the same pixels, scores each run on all its out-of-fold pixels together and writes for each region:
  comparison.csv   one row per run: macro-F1, overall accuracy, F1 / precision / recall per class, and for the
                   headline metrics the difference to each reference run (e.g. macro_f1_vs_E01_rf = run - E01 rf)
The table goes to experiments/comparison/<region>/ (copied to the documentation when the results are reported).
Plain scores only; the earlier version with block-bootstrap confidence intervals and paired tests is kept in
experiments/archive/bootstrap_scoring_2026-12-18/.

Run (on the Mac, after the results are copied from the cluster)
---------------------------------------------------------------
    python experiments/compare_experiments.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ================================ SETTINGS ================================
ROOT = Path(__file__).resolve().parents[1] / "experiments"   # experiment folders E0*/results/
EXPERIMENTS = "E0[1-4]_*"                          # E05 has its own tables (E05_prithvi_strategies/report.py)
REGIONS = ["morocco", "utah"]
REFERENCES = {"E01_rf": "E01_s2_pixel_baseline/rf",          # runs every other run is compared with
              "E03_utae": "E03_utae/utae"}
METRICS = ["macro_f1", "f1_rainfed"]               # headline: macro-F1 of irrigated and rainfed
EXCLUDE = ["E02_temporal_nn/ltae"]                 # runs left out of the table (pixel L-TAE: on hold, under review)
OUT_DIR = ROOT / "comparison"
# ==========================================================================

# fixed definitions (the same in every experiment)
CLASSES = [1, 2]                                   # label codes: 1 irrigated, 2 rainfed
CLASS_NAMES = {1: "irrigated", 2: "rainfed"}


def metrics_from_confusion(cm_pix):
    """cm_pix: 2 x 2 pixel confusion (rows true class, columns predicted class, order of CLASSES). Returns macro-F1
    (headline: mean F1 of irrigated and rainfed), overall accuracy and F1 / precision / recall per class, as in
    every run.py."""
    out = {}
    tp = np.diag(cm_pix)
    fp, fn = cm_pix.sum(0) - tp, cm_pix.sum(1) - tp
    d = 2 * tp + fp + fn
    f1 = np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    out["macro_f1"] = float(f1.mean())
    out["overall_accuracy"] = float(tp.sum() / max(cm_pix.sum(), 1))
    for i, c in enumerate(CLASSES):
        out[f"f1_{CLASS_NAMES[c]}"] = float(f1[i])
        out[f"precision_{CLASS_NAMES[c]}"] = float(prec[i])
        out[f"recall_{CLASS_NAMES[c]}"] = float(rec[i])
    return out


if __name__ == "__main__":
    for region in REGIONS:
        # every finished run of this region: "E04_frozen_geofm/prithvi" -> its out-of-fold predictions
        paths = {f"{p.parents[3].name}/{p.parent.name}": p
                 for p in sorted(ROOT.glob(f"{EXPERIMENTS}/results/{region}/*/oof_predictions.parquet"))}
        paths = {k: p for k, p in paths.items() if k not in EXCLUDE}
        if not paths:
            print(f"{region}: no results yet")
            continue
        oofs = {k: pd.read_parquet(p).sort_values(["season", "sample_idx"]).reset_index(drop=True)
                for k, p in paths.items()}

        # all runs must be scored on exactly the same pixels, otherwise their scores are not comparable
        first = next(iter(oofs))
        ids = oofs[first][["season", "sample_idx"]].to_numpy()
        for k, o in oofs.items():
            if not np.array_equal(o[["season", "sample_idx"]].to_numpy(), ids):
                raise SystemExit(f"{region}: {k} was scored on other pixels than {first}")

        # scores of all out-of-fold pixels together, one row per run
        rows = []
        for k, o in oofs.items():
            cm = pd.crosstab(o["label"], o["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_numpy()
            rows.append({"run": k, **metrics_from_confusion(cm)})
        table = pd.DataFrame(rows).set_index("run")

        # difference to each reference run (run - reference) for the headline metrics
        for name, ref in REFERENCES.items():
            if ref not in table.index:
                print(f"  {region}: reference {ref} not finished, no differences to it")
                continue
            for x in METRICS:
                table[f"{x}_vs_{name}"] = table[x] - table.loc[ref, x]

        table = table.sort_values("macro_f1", ascending=False).reset_index()
        out = OUT_DIR / region
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "comparison.csv", index=False)
        print(f"\n== {region}\n" + table[["run"] + [c for c in table if c.startswith(tuple(METRICS))]]
              .round(3).to_string(index=False))
