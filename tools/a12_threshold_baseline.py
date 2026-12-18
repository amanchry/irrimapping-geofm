"""
a12_threshold_baseline.py  —  can one NDVI / NDWI threshold separate irrigated from rainfed pixels in Morocco?
==============================================================================================================

Tests the simplest possible classifier on the Morocco pixel samples (pixelwise_run/04_make_pixel_samples.py, both
agricultural years pooled): "irrigated if the index of one month is above a threshold".
  A  the fixed rule suggested in the review: NDWI (B8 vs B11) in January > -0.1;
  B  the best single rule, chosen out-of-fold: for each test fold, the index (NDVI or NDWI), the month (or the annual
     maximum / mean) and the threshold that give the highest balanced accuracy on the other 4 folds;
  C  the same, but with a separate rule per zone (only zones with both classes in the training folds).
Scores: overall accuracy, balanced accuracy, recall and precision per class; overall, per zone and year, per crop
group (survey: seasonal crop, trees, trees + seasonal, ...) and per irrigation method. A month without a clear
observation has no index value; such pixels are predicted irrigated (the majority class) and counted.
Writes outputs/morocco/threshold_baseline/ (CSV tables, threshold_baseline.png).

Run (Mac, needs outputs/morocco/data_training_prep/04_pixel_samples/<season>/ and the survey shapefile):
    source ~/.zshrc; conda activate condaml
    python tools/a12_threshold_baseline.py
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]

# ================================ SETTINGS ================================
SAMPLES = R / "outputs" / "morocco" / "data_training_prep" / "04_pixel_samples"
SEASONS = ["2023-24", "2024-25"]
SURVEY = R / "data" / "Morocco_field_survey" / "lulc_fielddata.shp"
OUT = R / "outputs" / "morocco" / "threshold_baseline"
MONTHS = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
FIXED_RULE = ("NDWI", "Jan", -0.1)              # the rule of the review comment
N_THRESHOLDS = 200                              # candidate thresholds per feature (quantiles of the training pixels)
IRR, RF = 1, 2                                  # class codes of the pixel samples
# ==========================================================================


def load():
    dfs, xs = [], []
    for s in SEASONS:
        d = pd.read_parquet(SAMPLES / s / "pixels.parquet")
        d["season"] = s.replace("-", "/")
        dfs.append(d)
        xs.append(np.load(SAMPLES / s / "pixels_X.npy", mmap_mode="r"))
    df = pd.concat(dfs, ignore_index=True)
    bands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    b = {k: np.concatenate([x[:, :, bands.index(k)] for x in xs]).astype(np.float32) for k in ["B4", "B8", "B11"]}
    for k in b:
        b[k][b[k] == -32768] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = {"NDVI": (b["B8"] - b["B4"]) / (b["B8"] + b["B4"]), "NDWI": (b["B8"] - b["B11"]) / (b["B8"] + b["B11"])}
    sv = gpd.read_file(SURVEY)[["parcel_id", "crop", "irrigation"]].drop_duplicates("parcel_id")
    df = df.merge(sv, on="parcel_id", how="left")
    df["crop"] = df["crop"].fillna("unknown")
    df["irrigation"] = df["irrigation"].fillna("unknown").str.replace("IrrigationFlood Irrigation", "Irrigation")
    df["zone"] = df["zone"].replace({"el haouz": "El Haouz", "Statte": "Settat"})
    return df, idx


def features(idx):
    """name -> [pixels] values: every month of both indices, plus their annual maximum and mean."""
    f = {}
    for k, a in idx.items():
        for m, name in enumerate(MONTHS):
            f[(k, name)] = a[:, m]
        with np.errstate(all="ignore"):
            f[(k, "max")] = np.nanmax(np.where(np.isnan(a), -np.inf, a), axis=1)
            f[(k, "max")][np.isinf(f[(k, "max")])] = np.nan
            f[(k, "mean")] = np.nanmean(a, axis=1)
    return f


def predict(v, thr):
    p = np.full(v.shape, IRR)
    p[v <= thr] = RF                                 # irrigated if above the threshold; NaN stays irrigated
    return p


def scores(y, p):
    tp_i, tp_r = np.sum((y == IRR) & (p == IRR)), np.sum((y == RF) & (p == RF))
    n_i, n_r = np.sum(y == IRR), np.sum(y == RF)
    pi, pr = np.sum(p == IRR), np.sum(p == RF)
    rec_i = tp_i / n_i if n_i else np.nan
    rec_r = tp_r / n_r if n_r else np.nan
    return {"pixels": len(y), "irrigated": int(n_i), "rainfed": int(n_r),
            "overall_acc": (tp_i + tp_r) / len(y) if len(y) else np.nan,
            "balanced_acc": np.nanmean([rec_i, rec_r]) if n_i and n_r else np.nan,
            "recall_irr": rec_i, "recall_rf": rec_r,
            "precision_irr": tp_i / pi if pi else np.nan, "precision_rf": tp_r / pr if pr else np.nan}


def best_rule(f, y, rows):
    """(feature, threshold, balanced accuracy) with the highest balanced accuracy on `rows`."""
    best = (None, None, -1)
    yi = y[rows]
    ni, nr = np.sum(yi == IRR), np.sum(yi == RF)
    if ni == 0 or nr == 0:
        return best
    for name, v in f.items():
        vr = v[rows]
        ok = ~np.isnan(vr)
        cand = np.unique(np.nanquantile(vr[ok], np.linspace(0.005, 0.995, N_THRESHOLDS)))
        # recall of each class for every candidate threshold (NaN pixels count as irrigated)
        vi, vrf = np.sort(np.where(np.isnan(vr[yi == IRR]), np.inf, vr[yi == IRR])), np.sort(vr[(yi == RF) & ok])
        rec_r = np.searchsorted(vrf, cand, side="right") / nr        # rainfed at or below the threshold
        rec_i = 1 - np.searchsorted(vi, cand, side="right") / ni     # irrigated above the threshold
        ba = (rec_i + rec_r) / 2
        k = int(np.argmax(ba))
        if ba[k] > best[2]:
            best = (name, float(cand[k]), float(ba[k]))
    return best


def by_group(df, y, p, cols):
    out = []
    for key, g in df.groupby(cols, sort=True):
        r = scores(y[g.index], p[g.index])
        out.append({**dict(zip(cols, key if isinstance(key, tuple) else (key,))), **r})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, idx = load()
    y = df["label"].to_numpy()
    f = features(idx)
    folds = df["fold"].to_numpy()
    print(f"{len(df):,} pixels ({np.sum(y == IRR):,} irrigated, {np.sum(y == RF):,} rainfed)")
    print(pd.crosstab([df.zone], [df.season, df.class_name]))

    # A · the fixed rule of the review comment
    k, m, thr = FIXED_RULE
    pA = predict(f[(k, m)], thr)
    print(f"\nA · {k} {m} > {thr}: missing month {np.isnan(f[(k, m)]).mean():.1%} of pixels")
    # B · best single rule, out of fold
    pB = np.zeros_like(y)
    rulesB = []
    for t in range(5):
        name, th, ba = best_rule(f, y, np.where(folds != t)[0])
        rows = folds == t
        pB[rows] = predict(f[name][rows], th)
        rulesB.append({"test_fold": t, "index": name[0], "month": name[1], "threshold": th, "train_balanced_acc": ba})
    # C · best rule per zone (zones with both classes in the training folds), out of fold
    pC = pB.copy()
    rulesC = []
    for z, g in df.groupby("zone"):
        for t in range(5):
            tr = g.index[(g.fold != t)].to_numpy()
            te = g.index[(g.fold == t)].to_numpy()
            if len(te) == 0:
                continue
            name, th, ba = best_rule(f, y, tr)
            if name is None:
                continue                                              # one class only: keep the global rule
            pC[te] = predict(f[name][te], th)
            rulesC.append({"zone": z, "test_fold": t, "index": name[0], "month": name[1], "threshold": th,
                           "train_balanced_acc": ba})

    tabs = {}
    for lab, p in [("A_fixed_NDWI_Jan", pA), ("B_best_single_rule", pB), ("C_rule_per_zone", pC)]:
        tabs[lab] = pd.DataFrame([{"rule": lab, "group": "all Morocco", **scores(y, p)}])
        both = df.zone.isin(["Doukkala", "Souss"]).to_numpy()
        tabs[lab] = pd.concat([tabs[lab], pd.DataFrame([{"rule": lab, "group": "Doukkala + Souss (both classes)",
                                                          **scores(y[both], p[both])}])])
        by_group(df, y, p, ["zone", "season"]).assign(rule=lab).to_csv(OUT / f"{lab}_by_zone_season.csv", index=False)
        by_group(df, y, p, ["class_name", "crop"]).assign(rule=lab).to_csv(OUT / f"{lab}_by_crop.csv", index=False)
        by_group(df, y, p, ["class_name", "irrigation"]).assign(rule=lab).to_csv(OUT / f"{lab}_by_irrigation.csv",
                                                                                 index=False)
    summary = pd.concat(tabs.values(), ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(rulesB).to_csv(OUT / "B_rules_per_fold.csv", index=False)
    pd.DataFrame(rulesC).to_csv(OUT / "C_rules_per_zone_fold.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", summary.round(3).to_string(index=False))
    print("\nB rules:\n", pd.DataFrame(rulesB).round(3).to_string(index=False))
    print("\nC rules:\n", pd.DataFrame(rulesC).round(3).to_string(index=False))
    for lab in ["A_fixed_NDWI_Jan", "B_best_single_rule"]:
        print(f"\n{lab} by zone and season:\n", pd.read_csv(OUT / f"{lab}_by_zone_season.csv").round(3)
              [["zone", "season", "irrigated", "rainfed", "overall_acc", "balanced_acc", "recall_irr", "recall_rf"]]
              .to_string(index=False))
        print(f"\n{lab} by crop:\n", pd.read_csv(OUT / f"{lab}_by_crop.csv").round(3)
              [["class_name", "crop", "pixels", "recall_irr", "recall_rf"]].to_string(index=False))
        print(f"\n{lab} by irrigation:\n", pd.read_csv(OUT / f"{lab}_by_irrigation.csv").round(3)
              [["class_name", "irrigation", "pixels", "recall_irr", "recall_rf"]].to_string(index=False))

    # balanced accuracy of the best threshold per feature (chosen and scored on all pixels: an upper bound)
    curve = []
    allrows = np.arange(len(y))
    both = np.where(df.zone.isin(["Doukkala", "Souss"]))[0]
    for (k, m), v in f.items():
        for lab, rows in [("all Morocco", allrows), ("Doukkala + Souss", both)]:
            _, _, ba = best_rule({(k, m): v}, y, rows)
            curve.append({"index": k, "month": m, "pixels": lab, "best_balanced_acc": ba})
    curve = pd.DataFrame(curve)
    curve.to_csv(OUT / "best_threshold_per_feature.csv", index=False)
    figure(df, y, f, pA, pB, summary, curve)


def figure(df, y, f, pA, pB, summary, curve):
    k, m, thr = FIXED_RULE
    v = f[(k, m)]
    fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.suptitle(f"Can one threshold separate irrigated from rainfed pixels? Morocco pixel samples, 2023/24 + 2024/25 "
                 f"({len(y):,} pixels)", fontsize=14)
    bins = np.linspace(-0.6, 0.7, 80)
    for ax, (title, rows) in zip(axs[0, :2], [("all zones", np.ones(len(y), bool)),
                                              ("Doukkala + Souss only (the zones with both classes)",
                                               df.zone.isin(["Doukkala", "Souss"]).to_numpy())]):
        for c, col, lab in [(IRR, "#1f5f8b", "irrigated"), (RF, "#c0392b", "rainfed")]:
            vv = v[rows & (y == c)]
            vv = vv[~np.isnan(vv)]
            wrong = np.mean(vv <= thr) if c == IRR else np.mean(vv > thr)
            ax.hist(vv, bins=bins, density=True, alpha=0.5, color=col,
                    label=f"{lab} ({len(vv):,} px): {wrong:.0%} on the wrong side")
        ax.axvline(thr, color="k", ls="--", lw=1.2)
        ax.text(thr, ax.get_ylim()[1] * 0.97, f" {thr}", va="top", fontsize=9)
        ax.set_title(f"{k} in {m}: {title}", fontsize=11, loc="left")
        ax.set_xlabel(f"{k} ({m})")
        ax.legend(fontsize=9, loc="upper left")
    ax = axs[0, 2]
    t = pd.crosstab(df.zone, df.class_name)
    t = t.loc[t.sum(1).sort_values().index]
    ax.barh(t.index, t["Irrigated"], color="#1f5f8b", label="irrigated")
    ax.barh(t.index, t["Rainfed"], left=t["Irrigated"], color="#c0392b", label="rainfed")
    for i, (z, r) in enumerate(t.iterrows()):
        ax.text(r.sum() + 1500, i, f"{r['Rainfed'] / r.sum():.0%} rainfed", va="center", fontsize=9)
    ax.set_xlim(0, t.sum(1).max() * 1.3)
    ax.set_title("Pixels per zone: rainfed only in Doukkala and Souss", fontsize=11, loc="left")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlabel("pixels")

    ax = axs[1, 0]
    feats = MONTHS + ["max", "mean"]
    for (ix, ls) in [("NDVI", "-"), ("NDWI", "--")]:
        for lab, col in [("all Morocco", "0.3"), ("Doukkala + Souss", "#d35400")]:
            c = curve[(curve["index"] == ix) & (curve["pixels"] == lab)].set_index("month").loc[feats]
            ax.plot(range(len(feats)), c["best_balanced_acc"], ls=ls, marker="o", ms=3, color=col, label=f"{ix}, {lab}")
    ax.set_xticks(range(len(feats)), feats, fontsize=8)
    ax.axhline(0.5, color="0.7", lw=0.8)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("balanced accuracy of the best threshold")
    ax.set_title("Best single threshold per month (upper bound: chosen on all pixels)", fontsize=11, loc="left")
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axs[1, 1]
    rows = []
    for lab, p in [("A: NDWI Jan > -0.1", pA), ("B: best rule (out-of-fold)", pB)]:
        for (cls, crop), g in df.groupby(["class_name", "crop"]):
            if len(g) < 2000:
                continue
            correct = np.mean(p[g.index] == y[g.index])
            rows.append((lab, f"{cls}: {crop}", correct, len(g)))
    rr = pd.DataFrame(rows, columns=["rule", "group", "correct", "n"])
    groups = rr["group"].unique()
    w = 0.38
    for i, (lab, col) in enumerate([("A: NDWI Jan > -0.1", "#7f8c8d"), ("B: best rule (out-of-fold)", "#2e86c1")]):
        s = rr[rr.rule == lab].set_index("group").loc[groups]
        ax.barh(np.arange(len(groups)) + i * w, s["correct"], height=w, color=col, label=lab)
    ax.set_yticks(np.arange(len(groups)) + w / 2,
                  [f"{g} ({rr[rr.group == g].n.iloc[0]:,})" for g in groups], fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of pixels classified correctly")
    ax.set_title("Correct per class and crop group (survey)", fontsize=11, loc="left")
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axs[1, 2]
    ax.axis("off")
    s = summary.copy()
    s["rule"] = s["rule"].map({"A_fixed_NDWI_Jan": "A: NDWI Jan > -0.1", "B_best_single_rule": "B: best rule",
                               "C_rule_per_zone": "C: rule per zone"})
    cell = [[r.rule, "all" if r.group == "all Morocco" else "Douk.+Souss", f"{r.overall_acc:.1%}", f"{r.balanced_acc:.1%}",
             f"{r.recall_irr:.1%}", f"{r.recall_rf:.1%}"] for r in s.itertuples()]
    tb = ax.table(cellText=cell, colLabels=["rule", "pixels", "overall\nacc.", "balanced\nacc.", "irrigated\nrecall",
                                            "rainfed\nrecall"], loc="center", cellLoc="center",
                  colWidths=[0.27, 0.17, 0.13, 0.14, 0.14, 0.14])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 2.0)
    ax.set_title("Scores (B and C: rule chosen on the other 4 folds)", fontsize=11, loc="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "threshold_baseline.png", dpi=130)
    print(OUT / "threshold_baseline.png")


if __name__ == "__main__":
    main()
