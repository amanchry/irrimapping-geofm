"""
E05_prithvi_strategies/report.py  —  tables and figures of E05 (frozen / LoRA / fine-tuned / scratch)
=========================================================================================================

Reads the finished runs results/<region>/<strategy>_p<percent>/ and writes
  results/<region>/summary.csv      one row per run: scores (all out-of-fold pixels together), trainable
                                    parameters, epochs, time per epoch, GPU hours, labelled parcels used
  results/<region>/differences.csv  differences of the scores at every training share: fine-tuned - frozen (effect
                                    of training the encoder), fine-tuned - scratch (effect of the pretrained
                                    weights), frozen - scratch, LoRA - frozen (effect of the adapters), fine-tuned -
                                    LoRA (full vs parameter-efficient), LoRA - scratch (only the finished runs enter)
  docs/experiments/figures/e05_curves.png          training loss, validation loss, validation macro-F1 per epoch
                                                   (100% of the labels; mean over rounds and seeds, band = range)
  docs/experiments/figures/e05_label_fraction.png  out-of-fold macro-F1 against the share of training parcels, with
                                                   E03 U-TAE and E01 random forest (100%) as reference lines
  docs/experiments/figures/e05_confusion.png       confusion matrices at 100%

Run (Mac, after the results are copied from the cluster)
--------------------------------------------------------
    python experiments/E05_prithvi_strategies/report.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# ================================ SETTINGS ================================
REGION = "morocco"                                 # "morocco" (first) | "utah" (later)
STRATEGIES = {"scratch": ("From scratch", "#969696"), "frozen": ("Frozen", "#3182bd"),
              "lora": ("LoRA", "#31a354"), "finetune": ("Full fine-tuning", "#e6550d")}
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
COMPARISONS = [("finetune", "frozen"), ("finetune", "scratch"), ("frozen", "scratch"),
               ("lora", "frozen"), ("finetune", "lora"), ("lora", "scratch")]
METRICS = ["macro_f1", "f1_rainfed"]               # headline: macro-F1 of irrigated and rainfed
REFERENCE_RUNS = {"E03 U-TAE": "E03_utae/results/{region}/utae", "E01 random forest": "E01_s2_pixel_baseline/results/{region}/rf"}
CURVE_FRACTION = 1.0                               # training share shown in the learning curves
# ==========================================================================

EXP = Path(__file__).resolve().parent
RES = EXP / "results" / REGION
FIG = ROOT / "docs" / "experiments" / "figures"
CLASSES = ["irrigated", "rainfed"]


def run_name(strategy, fraction):
    return f"{strategy}_p{round(fraction * 100):03d}"


def finished():
    return {(s, f): RES / run_name(s, f) for s in STRATEGIES for f in FRACTIONS
            if (RES / run_name(s, f) / "oof_predictions.parquet").exists()}


def trainable_millions(d):
    m = re.search(r"trainable parameters: ([\d.]+) M", (d / "run.log").read_text())
    return float(m.group(1)) if m else np.nan


def summary(runs):
    rows = []
    for (s, f), d in runs.items():
        m = pd.read_csv(d / "metrics.csv").set_index("metric")
        h = pd.read_csv(d / "training_history.csv")
        per_run = h.groupby(["round", "seed"])
        best_epoch = h.loc[per_run["val_macro_f1"].idxmax(), "epoch"]
        row = {"run": d.name, "strategy": s, "fraction": f}
        for x in METRICS + ["f1_irrigated", "recall_rainfed", "precision_rainfed"]:
            if x in m.index:
                row[x] = m.loc[x, "value"]
        row.update({"trainable_M": trainable_millions(d), "epochs_mean": per_run["epoch"].max().mean(),
                    "best_epoch_mean": best_epoch.mean(), "seconds_per_epoch": h["seconds"].median(),
                    "gpu_hours": h["seconds"].sum() / 3600})
        sub = d / "label_subset.csv"
        if sub.exists():
            t = pd.read_csv(sub)
            row["parcels_per_round"] = (t["parcels_irrigated"] + t["parcels_rainfed"]).mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["fraction", "strategy"])


def differences(table):
    """Score of strategy a minus score of strategy b at the same training share, for every pair in COMPARISONS
    whose two runs are finished. Plain differences of the scores in summary.csv."""
    score = table.set_index(["strategy", "fraction"])
    rows = []
    for f in FRACTIONS:
        for a, b in COMPARISONS:
            if (a, f) not in score.index or (b, f) not in score.index:
                continue
            for x in METRICS:
                rows.append({"fraction": f, "comparison": f"{a} - {b}", "metric": x,
                             "difference": score.loc[(a, f), x] - score.loc[(b, f), x]})
    return pd.DataFrame(rows)


def fig_curves(runs):
    panels = [("loss", "training loss"), ("val_loss", "validation loss"),
              ("val_macro_f1", "validation macro-F1 (irrigated, rainfed)")]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for s, (label, color) in STRATEGIES.items():
        d = runs.get((s, CURVE_FRACTION))
        if d is None:
            continue
        h = pd.read_csv(d / "training_history.csv")
        for a, (col, title) in zip(ax, panels):
            g = h.groupby("epoch")[col]
            a.plot(g.mean().index, g.mean(), color=color, label=label)
            a.fill_between(g.min().index, g.min(), g.max(), color=color, alpha=0.15, lw=0)
            a.set_title(title, fontsize=10)
            a.set_xlabel("epoch")
            a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{REGION.title()}, {CURVE_FRACTION:.0%} of the training parcels: mean over rounds and seeds "
                 "(band = range; runs stop early at different epochs)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "e05_curves.png", dpi=130)
    plt.close(fig)


def fig_fraction(table):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    refs = {}
    for name, path in REFERENCE_RUNS.items():
        p = ROOT / "experiments" / path.format(region=REGION) / "metrics.csv"
        if p.exists():
            refs[name] = pd.read_csv(p).set_index("metric")["value"]
    for a, x in zip(ax, METRICS):
        for s, (label, color) in STRATEGIES.items():
            t = table[table["strategy"] == s].sort_values("fraction")
            if t.empty:
                continue
            pct = t["fraction"] * 100
            a.plot(pct, t[x], color=color, marker="o", label=label)
        for (name, r), ls in zip(refs.items(), ["--", ":"]):
            a.axhline(r[x], color="k", lw=0.8, ls=ls, label=f"{name} (100%)")
        a.set_xscale("log")
        a.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        a.minorticks_off()
        a.set_xlabel("share of the training parcels")
        a.set_title({"macro_f1": "macro-F1 (irrigated, rainfed)", "f1_rainfed": "rainfed F1"}[x], fontsize=10)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("out-of-fold score")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "e05_label_fraction.png", dpi=130)
    plt.close(fig)


def fig_confusion(runs):
    keys = [(s, 1.0) for s in STRATEGIES if (s, 1.0) in runs]
    if not keys:
        return
    fig, ax = plt.subplots(1, len(keys), figsize=(4.4 * len(keys), 4), squeeze=False)
    for a, k in zip(ax[0], keys):
        o = pd.read_parquet(runs[k] / "oof_predictions.parquet", columns=["label", "pred"])
        cm = pd.crosstab(o["label"], o["pred"]).reindex(index=[1, 2], columns=[1, 2], fill_value=0).to_numpy()
        share = cm / cm.sum(1, keepdims=True)
        a.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                a.text(j, i, f"{share[i, j]:.2f}\n({cm[i, j]:,})", ha="center", va="center", fontsize=8,
                       color="white" if share[i, j] > 0.5 else "black")
        a.set_xticks(range(len(CLASSES)), CLASSES, fontsize=8)
        a.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
        a.set_xlabel("predicted")
        a.set_ylabel("reference")
        a.set_title(f"{REGION.title()} · {STRATEGIES[k[0]][0]} (100%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "e05_confusion.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    runs = finished()
    if not runs:
        raise SystemExit(f"no finished E05 runs in {RES}")
    FIG.mkdir(parents=True, exist_ok=True)
    table = summary(runs)
    table.to_csv(RES / "summary.csv", index=False)
    print(table[["run"] + METRICS + ["trainable_M", "best_epoch_mean", "seconds_per_epoch", "gpu_hours"]]
          .round(3).to_string(index=False))
    t = differences(table)
    if len(t):
        t.to_csv(RES / "differences.csv", index=False)
        print(t.round(3).to_string(index=False))
    fig_curves(runs)
    fig_fraction(table)
    fig_confusion(runs)
    print(f"Figures in {FIG}")
