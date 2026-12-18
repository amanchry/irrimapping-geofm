"""
E01_s2_pixel_baseline/run.py  —  E01: Sentinel-2 pixel time series with random forest and gradient boosting
============================================================================================================

Question: how well do the raw Sentinel-2 time series of single pixels separate irrigated from rainfed pixels of
the surveyed parcels?

How the script works, step by step (what main() runs, in order)
---------------------------------------------------------------
N = number of labelled pixels (both agricultural years pooled).
1. load_samples      : pixel files on disk -> pixel table df (N rows: label, fold, block, ...) and the raw monthly
                       series X [N pixels, 12 months, 19 values] int16. Gives one training example per pixel.
2. s2_series         : X -> [N, 12 months, 12 S2 bands] float32; months without a clear observation become NaN, so
                       that cloudy months are not mistaken for real reflectance.
3. fill_time         : [N, 12, 12] -> [N, 12, 12]; the NaN months are filled by linear interpolation in time,
                       because random forest and boosting need a value in every feature.
4. add_indices       : [N, 12, 12] -> [N, 12 months, 14 channels] (12 bands + NDVI + NDWI).
5. reshape           : [N, 12, 14] -> [N, 168]; each pixel becomes one row of 168 numbers (the tree models do not
                       know about time, they only see a flat feature vector).
6. For each model ("rf", then "hgb") and each of the 5 rounds of the 5-fold spatial cross-validation (rounds()):
   a. features never observed are filled with the training median (computed on the 3 training folds only);
   b. every hyperparameter set of the grid (grid(), make_model()) is trained on the 3 training folds and scored on
      the validation fold with macro-F1 (macro_f1());
   c. the best set predicts the test fold -> class probabilities [n_test, 2] (the out-of-fold predictions);
   d. random forest only: permutation_importance() on up to IMPORTANCE_PIXELS test pixels -> drop in macro-F1 per
      month and per band.
7. save_run          : out-of-fold probabilities [N, 2] -> metrics with 95% block-bootstrap CI (score()), metrics
                       per year and zone (score_groups()), confusion figure, run configuration and importance tables.

What it does
------------
1. Reads the labelled pixels of data_training_prep/06_make_pixel_samples.py: 2 classes (1 irrigated, 2 rainfed);
   Morocco 2023/24 + 2024/25 pooled (Utah 2023/24 later). At most 100 inner pixels per parcel.
2. Features per pixel: 12 months x (12 Sentinel-2 bands + NDVI + NDWI) = 168 values. Months without a clear
   observation are filled by linear interpolation in time; a band never observed is filled with the training median.
3. 5-fold spatial cross-validation (5 rounds): in round k fold k is the test fold, fold k+1 the validation
   fold and the other 3 folds train. Every hyperparameter set in the grid is trained on the training folds and
   scored on the validation fold (macro-F1 of irrigated and rainfed); the best one predicts the test fold.
   After 5 rounds every pixel has one out-of-fold prediction.
4. Out-of-fold metrics with 95% block-bootstrap CI (resampling the 20 km blocks); grouped permutation importance
   per month and per band (random forest; test folds; drop in macro-F1).

Output: experiments/E01_s2_pixel_baseline/results/<region>/<model>/
    oof_predictions.parquet, metrics.csv, metrics_by_group.csv, confusion.png, run_config.json, run.log,
    chosen_params.csv, importance_month.csv, importance_band.csv (rf)

Run (from the project folder; CPU)
----------------------------------
    python experiments/E01_s2_pixel_baseline/run.py
    # cluster: sbatch --export=ALL,SCRIPT=experiments/E01_s2_pixel_baseline/run.py,EXPERIMENT_REGION=morocco jobs/step_cpu.sbatch
QUICK_TEST = True runs on 20,000 pixels with a small grid (fast check of the chain).
"""
import json
import logging
import os
import platform
import subprocess
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score


def env_setting(name, default):
    """A setting can be overridden from the job (sbatch --export=EXPERIMENT_<NAME>=...); otherwise the default.

    Input: the setting name (e.g. "REGION") and its default value. Output: the value to use, converted to the type
    of the default. This lets the same script run on the cluster for another region without editing the file."""
    v = os.environ.get(f"EXPERIMENT_{name}")               # e.g. EXPERIMENT_REGION=utah
    if v is None or v == "":
        return default                                      # not set: use the value written below
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")            # "1" / "true" -> True
    return type(default)(v) if default is not None else v  # convert to the type of the default (str, int, float)


# ================================ SETTINGS ================================
# Everything that may be changed between runs is set here (no command-line arguments). The two grids are the
# hyperparameter sets tried in every round; the one with the best validation macro-F1 is used for the test fold.
EXP_DIR = Path(__file__).resolve().parent                  # experiments/E01_s2_pixel_baseline/
ROOT = Path(__file__).resolve().parents[2]                 # project folder
REGION = env_setting("REGION", "morocco")                  # "morocco" (first) | "utah" (later)
MODELS = ["rf", "hgb"]                                     # random forest, histogram gradient boosting
RF_GRID = {"max_features": ["sqrt", 0.33], "min_samples_leaf": [1, 5]}   # 4 random-forest settings tried per round
# max_features: share of the 168 features each tree split may choose from ("sqrt" = about 13, 0.33 = 55);
# min_samples_leaf: smallest number of pixels in a leaf (5 gives smoother, less over-fitted trees than 1)
RF_TREES = 500
# learning_rate: how much each new tree corrects the previous ones; max_leaf_nodes: size (complexity) of each tree
HGB_GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63]}    # 4 boosting settings tried per round
HGB_MAX_ITER = 1000                                        # early stopping on an internal 10% split (n_iter_no_change 20)
IMPORTANCE = True                                          # permutation importance per month and band (rf)
IMPORTANCE_PIXELS = 20000                                  # test pixels per round used for the importance
N_JOBS = -1                                                # all CPU cores
SEED = 42
QUICK_TEST = env_setting("QUICK_TEST", False)
# ==========================================================================

# fixed definitions (the same in every experiment)
# Keeping these identical across E01-E05 makes the results directly comparable: same classes, same folds, same
# bootstrap draws.
CLASSES = [1, 2]                                           # label codes: 1 irrigated, 2 rainfed
CLASS_NAMES = {1: "irrigated", 2: "rainfed"}
N_CLASSES = len(CLASSES)
SEASONS = {"morocco": ["2023/24", "2024/25"], "utah": ["2023/24"]}      # agricultural years used per region
N_FOLDS = 5                                                # spatial folds (02_make_spatial_folds.py)
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
N_BOOT = 1000                                              # bootstrap draws for the confidence intervals
BOOT_SEED = 2024                                           # same draws in every experiment -> paired comparisons

if QUICK_TEST:                                             # small, fast version of the whole run
    RF_GRID = {"max_features": ["sqrt"], "min_samples_leaf": [5]}
    HGB_GRID = {"learning_rate": [0.1], "max_leaf_nodes": [31]}
    RF_TREES, HGB_MAX_ITER, IMPORTANCE_PIXELS = 100, 200, 2000


# =====================================================================================================================
# 1. Labelled pixels
# =====================================================================================================================
# Reads the labelled pixels prepared earlier (one folder per agricultural year) and pools the years into one table.
# Pixels without a spatial fold or with another label are dropped. Hands to section 2 the raw monthly values
# X [N, 12, 19] and to the validation loop the pixel table (label, fold, 20 km block, zone, ...).
def load_samples(region, quick=False, seed=42):
    """Pixel table df (one row per labelled pixel) and the pixel series X [N, 12 months, 19 bands] int16.
    The pixel files come from data_training_prep/06_make_pixel_samples.py, one folder per agricultural year.

    Inputs: region ("morocco" / "utah"); quick = keep only 20,000 random pixels; seed for that random choice.
    Outputs: df (N rows), X [N, 12, 19] int16 (12 S2 bands x 10,000, S2_NCLEAR, 6 S1 values per month; in the same
    row order as df) and info (dict from samples_info.json: band names, nodata value, first month)."""
    dfs, xs, info = [], [], None
    for season in SEASONS[region]:                                       # e.g. "2023/24", then "2024/25"
        d = ROOT / "outputs" / region / "data_training_prep" / "04_pixel_samples" / season.replace("/", "-")
        if not (d / "pixels.parquet").exists():
            raise SystemExit(f"{d}/pixels.parquet not found: run data_training_prep/06_make_pixel_samples.py "
                             f"for {region} {season} first")
        df = pd.read_parquet(d / "pixels.parquet")                       # label, parcel, fold, block, zone, tile, row/col ...
        # mmap_mode="r": the file is opened without reading it all into memory; only the rows selected below are read
        x = np.load(d / "pixels_X.npy", mmap_mode="r")                   # [N, 12, 19]: 12 S2 bands, S2_NCLEAR, 6 S1 values
        info = json.loads((d / "samples_info.json").read_text())         # band names, nodata value, first month
        df["season"] = season                                            # which year the pixel belongs to
        df["sample_idx"] = np.arange(len(df))                            # its row in that year's pixels.parquet
        keep = (df["fold"].to_numpy() >= 0) & df["label"].isin(CLASSES).to_numpy()   # drop pixels without a fold
        dfs.append(df[keep])
        xs.append(np.asarray(x[keep]))                                   # load the kept rows into memory
    df = pd.concat(dfs, ignore_index=True)                               # both years in one table
    X = np.concatenate(xs)                                               # [N, 12, 19], rows in the order of df
    if quick and len(df) > 20000:                                        # quick test: 20,000 random pixels
        # sorted so that df and X keep the same (original) row order
        pick = np.sort(np.random.default_rng(seed).choice(len(df), 20000, replace=False))
        df, X = df.iloc[pick].reset_index(drop=True), X[pick]
    # the same parcel_id can occur in both years; "2023/24|123" and "2024/25|123" are kept apart
    df["parcel_key"] = df["season"] + "|" + df["parcel_id"].astype(str)  # unique parcel id across the years
    return df, X, info


# =====================================================================================================================
# 2. Features: Sentinel-2 series, gap filling, NDVI / NDWI
# =====================================================================================================================
# Turns the raw monthly values into the feature table of the tree models: keep the 12 Sentinel-2 bands, mark cloudy
# months as missing, fill them in time, add NDVI and NDWI, and flatten to one row per pixel. Sentinel-1 values are
# not used in E01. Hands [N, 12, 14] (flattened to [N, 168] in main) to the validation loop.
def s2_series(X, info):
    """[N, 12, 12] float32 reflectance x 10,000 of the 12 Sentinel-2 bands; NaN where the month has no clear
    observation (no clear scene in the month, or a nodata value).

    Input: X [N, 12, 19] int16 and info (band names, nodata value). NaN is used (rather than the nodata number)
    so that fill_time can recognise the missing months and replace them."""
    mb = info["month_bands"]                                             # names of the 19 values per month
    s = X[:, :, [mb.index(b) for b in S2_BANDS]].astype(np.float32)      # keep the 12 S2 bands: -> [N, 12, 12]
    bad = (s == info["nodata"]).any(axis=2)                              # [N, 12] month with a nodata band
    if "S2_NCLEAR" in mb:
        bad |= X[:, :, mb.index("S2_NCLEAR")] <= 0                       # or no clear observation in that month
    # bad is [N, 12]; indexing the [N, 12, 12] array with it sets all 12 bands of every bad month at once
    s[bad] = np.nan                                                      # the whole month becomes missing
    return s


def fill_time(a):
    """Fill the missing months of a [N, T, C] array by linear interpolation in time. Missing first / last months
    take the nearest observed month; a pixel never observed in a band stays NaN.

    Input and output: [N pixels, T months, C channels] float32 (here T = 12, C = 12). Done for all pixels at once
    with array operations (no Python loop over pixels), which matters for millions of pixels.
    Example for one pixel and band, months 0-4: [0.20, NaN, NaN, 0.50, NaN] -> [0.20, 0.30, 0.40, 0.50, 0.50]."""
    n, t, c = a.shape
    steps = np.arange(t, dtype=np.float32)[None, :, None]               # month index 0 .. 11, shape [1, T, 1]
    valid = ~np.isnan(a)
    # running maximum along time of "month index where observed, else -1": for every month this gives the index of
    # the last observed month at or before it (-1 = none yet). Example above: [0, 0, 0, 3, 3]
    prev = np.maximum.accumulate(np.where(valid, steps, -1), axis=1)     # last observed month at or before each month
    # the same, run backwards in time (reverse, running minimum, reverse back); t = no later observation.
    # Example above: [0, 3, 3, 3, 5]
    nxt = np.minimum.accumulate(np.where(valid, steps, t)[:, ::-1], axis=1)[:, ::-1]   # next observed month
    # take_along_axis reads, for every pixel, month and band, the value at the month index given in prev / nxt;
    # clip keeps the indices -1 and t inside 0 .. t-1 (those cases are masked out below with hp / hn)
    pv = np.take_along_axis(a, np.clip(prev, 0, t - 1).astype(int), axis=1)   # value at the previous observation
    nv = np.take_along_axis(a, np.clip(nxt, 0, t - 1).astype(int), axis=1)    # value at the next observation
    hp, hn = prev >= 0, nxt < t                                          # is there an observation before / after?
    # e.g. month 1 between observations at months 0 and 3: w = 1/3, value = 0.20 + (0.50 - 0.20) x 1/3 = 0.30
    w = (steps - prev) / np.maximum(nxt - prev, 1)                       # position between the two (0 .. 1)
    filled = np.where(hp & hn, pv + (nv - pv) * w,                      # between two observations: interpolate
                      np.where(hp, pv, np.where(hn, nv, np.nan)))        # at the ends: copy the nearest; none: NaN
    return np.where(valid, a, filled).astype(np.float32)                 # observed months are kept as they are


def add_indices(series):
    """Append NDVI (B8, B4) and NDWI (B3, B8; McFeeters 1996) per month: [N, T, 12] -> [N, T, 14].

    NDVI = (B8 - B4) / (B8 + B4) (near-infrared vs red); NDWI is the McFeeters form (B3 - B8) / (B3 + B8) (green vs
    near-infrared). The indices are computed from the gap-filled bands, so they have no gaps where the bands have
    none. The trees could in principle learn these ratios from the bands, but giving them directly makes the
    vegetation and wetness signal available in a single split. A band never observed (NaN) gives a NaN index."""
    b = {name: series[:, :, i] for i, name in enumerate(S2_BANDS)}       # band name -> [N, T] array
    with np.errstate(divide="ignore", invalid="ignore"):                 # silence warnings for 0/0 and NaN inputs
        ndvi = (b["B8"] - b["B4"]) / (b["B8"] + b["B4"])                 # green vegetation
        ndwi = (b["B3"] - b["B8"]) / (b["B3"] + b["B8"])                 # open water / wetness (green vs NIR)
    # ndvi[..., None] turns [N, T] into [N, T, 1] so it can be stacked as a 13th / 14th channel
    return np.concatenate([series, ndvi[..., None], ndwi[..., None]], axis=2).astype(np.float32)


def feature_names(n_months=12):
    """Names of the 168 features in the order of the flattened array: B1_m01, B2_m01, ..., NDWI_m12.

    Flattening [N, 12, 14] row by row puts month 1 first (its 14 channels), then month 2, and so on:
    feature index = month x 14 + channel. Used to group the features by month or band in the importance."""
    return [f"{v}_m{m + 1:02d}" for m in range(n_months) for v in S2_BANDS + ["NDVI", "NDWI"]]


# =====================================================================================================================
# 3. Validation rounds
# =====================================================================================================================
# The pixels were assigned to 5 spatial folds by whole 20 km blocks (02_make_spatial_folds.py), so training and test
# pixels are never neighbours. A random pixel split would put pixels of the same parcel in training and test and
# give optimistic scores. This section only lists which folds play which role in each round.
def rounds():
    """5-fold spatial cross-validation: (round, training folds, validation fold, test fold). Round k tests fold k,
    validates on fold k+1 and trains on the other 3; over 5 rounds every fold is tested once

    Yields 5 tuples, e.g. round 0: (0, [2, 3, 4], 1, 0); round 4: (4, [1, 2, 3], 0, 4) (fold k+1 wraps to 0).
    The validation fold is used only to choose hyperparameters, so the test fold stays unseen until the end."""
    for k in range(N_FOLDS):
        val = (k + 1) % N_FOLDS
        yield k, [f for f in range(N_FOLDS) if f not in (k, val)], val, k


# =====================================================================================================================
# 4. Models
# =====================================================================================================================
# The two classical baselines. Random forest: many decision trees, each trained on a random resample of the pixels,
# whose class votes are averaged. Gradient boosting (HGB): trees added one after another, each correcting the errors
# of the ones before; "histogram" means the feature values are binned first, which makes it fast on millions of
# pixels. Both see each pixel as a flat vector of 168 numbers. Also here: the score used to pick
# hyperparameters (macro-F1) and the permutation importance.
def make_model(name, params):
    """A new, untrained model. class_weight='balanced' gives each class the same total weight (rainfed is rare).

    Inputs: name ("rf" / "hgb") and one hyperparameter set from grid(). Output: an unfitted scikit-learn classifier.
    'balanced' weights each pixel of class c by N / (2 x N_c). Example: with 89% irrigated pixels, irrigated
    weight ~0.56 and rainfed ~4.4, so both classes weigh the same in training and the model is not rewarded for
    predicting "irrigated" everywhere.
    HGB: up to HGB_MAX_ITER trees, but 10% of the training pixels are held out internally and training stops when
    the score there has not improved for 20 trees (early stopping), which avoids over-fitting and saves time."""
    if name == "rf":
        return RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced", n_jobs=N_JOBS,
                                      random_state=SEED, **params)
    return HistGradientBoostingClassifier(max_iter=HGB_MAX_ITER, class_weight="balanced", early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=20, random_state=SEED, **params)


def grid(name):
    """All combinations of the grid: [{'max_features': 'sqrt', 'min_samples_leaf': 1}, ...].

    2 values x 2 values -> 4 sets per model (1 set with QUICK_TEST)."""
    g = RF_GRID if name == "rf" else HGB_GRID
    # product(*g.values()) gives every combination of values; zip(g, v) pairs them back with the setting names
    return [dict(zip(g, v)) for v in product(*g.values())]


def macro_f1(y, p):
    """Mean F1 of irrigated and rainfed; p = class probabilities [n, 2] -> predicted class = the larger one.

    y: true labels [n] (1 / 2); column 0 of p is irrigated, column 1 rainfed (argmax 0 -> class 1, 1 -> class 2).
    Macro-F1 is used instead of overall accuracy because with mostly irrigated pixels a model that never predicts
    rainfed would still have a high accuracy but a rainfed F1 of 0."""
    return f1_score(y, np.array(CLASSES)[p.argmax(1)], labels=CLASSES, average="macro", zero_division=0)


def permutation_importance(model, x, y, rng):
    """Drop in macro-F1 when all features of one month (or one band over all months) are shuffled between pixels:
    the larger the drop, the more the model relies on that month / band.

    Inputs: a fitted model, test features x [n, 168], labels y [n], a random generator. Output: dict
    {"m01": drop, ..., "m12": drop, "B1": drop, ..., "NDWI": drop} (26 groups). Shuffling a whole group (not one
    feature at a time) is needed because neighbouring months and correlated bands carry the same information: the
    model could fall back on a neighbour and a single feature would look unimportant. A drop near 0 means the group
    is not used; a negative drop is noise."""
    base = macro_f1(y, model.predict_proba(x))                          # score with the true features
    names = feature_names()
    # column numbers of each group: month groups have 14 columns, band groups 12 (one per month)
    groups = {f"m{m + 1:02d}": [i for i, n in enumerate(names) if n.endswith(f"_m{m + 1:02d}")] for m in range(12)}
    groups.update({b: [i for i, n in enumerate(names) if n.startswith(f"{b}_m")] for b in S2_BANDS + ["NDVI", "NDWI"]})
    out = {}
    for g, cols in groups.items():
        xp = x.copy()
        perm = rng.permutation(len(x))                                  # random order of the pixels
        # the same permutation for all columns of the group keeps the values of one pixel together (a real
        # spectrum / series), but attaches them to the wrong pixel, so their link to the label is broken
        xp[:, cols] = x[perm][:, cols]                                  # this group's columns come from other pixels
        out[g] = base - macro_f1(y, model.predict_proba(xp))
    return out


# =====================================================================================================================
# 5. Metrics with block-bootstrap confidence intervals
# =====================================================================================================================
# Scores the out-of-fold predictions of all pixels together. The 95% confidence interval comes from a block
# bootstrap: whole 20 km blocks are resampled, because neighbouring pixels are not independent and resampling single
# pixels would give intervals that are too narrow. Everything is computed from per-block confusion matrices, so each
# of the 1,000 draws only needs a weighted sum of small 2 x 2 matrices.
def metrics_from_confusion(cm_pix):
    """cm_pix: 2 x 2 pixel confusion (rows = true class, columns = predicted class). Returns macro-F1 (headline),
    overall accuracy and F1 / precision / recall per class.

    Output: dict of floats, e.g. {"macro_f1": 0.81, "overall_accuracy": 0.93, "f1_irrigated": ..., ...}.
    F1 = 2TP / (2TP + FP + FN), the harmonic mean of precision and recall; a class with no pixels gets 0."""
    out = {}
    tp = np.diag(cm_pix)                                                 # correct pixels per class
    fp, fn = cm_pix.sum(0) - tp, cm_pix.sum(1) - tp                      # false positives / negatives per class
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


def block_confusions(oof, blocks):
    """One 2 x 2 confusion matrix per 20 km block: [n_blocks, 2, 2].

    Inputs: oof table (label, pred, block_id per pixel) and the list of block ids (fixes the order of axis 0).
    Summing over axis 0 gives the confusion matrix of all pixels."""
    pos = {b: i for i, b in enumerate(blocks)}                           # block id -> row number in cm_pix
    cm_pix = np.zeros((len(blocks), N_CLASSES, N_CLASSES))
    bi = oof["block_id"].map(pos).to_numpy()
    # np.add.at adds 1 at [block, true class - 1, predicted class - 1] for every pixel; unlike cm[...] += 1 it also
    # counts repeated index triples (many pixels fall in the same cell)
    np.add.at(cm_pix, (bi, oof["label"].to_numpy() - 1, oof["pred"].to_numpy() - 1), 1)   # count every pixel
    return cm_pix


def score(oof, n_boot=N_BOOT):
    """Point estimates and 95% CI. Pixels of one block are not independent, so the bootstrap resamples whole
    blocks: each draw picks n_blocks blocks with replacement and sums their confusion matrices.

    Output: table with one row per metric: value (all pixels), ci_low / ci_high (2.5% / 97.5% of the n_boot draws).
    The fixed BOOT_SEED gives the same block draws in every experiment, so differences between experiments can be
    compared draw by draw (paired)."""
    blocks = sorted(oof["block_id"].unique(), key=str)
    cm_pix = block_confusions(oof, blocks)
    point = metrics_from_confusion(cm_pix.sum(0))                        # all pixels together
    rng = np.random.default_rng(BOOT_SEED)
    # one draw: n_blocks random block numbers with replacement; bincount turns them into "how often each block was
    # drawn" (e.g. [2, 0, 1, ...]: block 0 twice, block 1 not at all)
    draws = np.stack([np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
                      for _ in range(n_boot)])                           # [n_boot, n_blocks]: times each block is drawn
    # tensordot(w, cm_pix, 1): [n_blocks] . [n_blocks, 2, 2] -> [2, 2], the confusion matrix of the resampled blocks
    boot = pd.DataFrame([metrics_from_confusion(np.tensordot(w, cm_pix, 1)) for w in draws])
    rows = [{"metric": k, "value": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
            for k, v in point.items()]
    return pd.DataFrame(rows)


def score_groups(oof):
    """Point estimates per agricultural year and per zone.

    Output: one row per group (e.g. season 2023/24, season 2024/25, each zone) with the pixel count and the metrics
    of metrics_from_confusion. No confidence interval here; it shows whether one year or zone is much harder."""
    rows = []
    for col in ["season", "zone"]:
        for value, g in oof.groupby(col):
            if col == "zone" and value == "":                            # pixels without a zone are skipped
                continue
            blocks = sorted(g["block_id"].unique(), key=str)
            m = metrics_from_confusion(block_confusions(g, blocks).sum(0))
            rows.append({"group": col, "value": value, "pixels": len(g), **m})
    return pd.DataFrame(rows)


# =====================================================================================================================
# 6. Output
# =====================================================================================================================
# Writes everything a run produces into results/<region>/<model>/: the out-of-fold predictions (so the metrics can
# be recomputed or compared with other experiments later), the metrics, a confusion figure, a log and the run
# configuration including the code version, so that every number in the thesis can be traced to its run.
def results_dir(run):
    """Output folder results/<region>/<run>/ (results_quick/... for QUICK_TEST, so test runs never overwrite real
    results); created if missing."""
    d = EXP_DIR / ("results_quick" if QUICK_TEST else "results") / REGION / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logger(out_dir):
    """Messages go to the screen and to run.log.

    One logger per output folder; old handlers are removed so that the "hgb" run does not also write into the
    run.log of "rf". mode="w" starts a fresh run.log on every run."""
    log = logging.getLogger(str(out_dir))
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(Path(out_dir) / "run.log", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def git_commit():
    """Code version of the run (written to run_config.json).

    Short git commit id, with "(uncommitted changes)" if files under experiments/ were edited after that commit;
    empty string if git is not available (e.g. on a machine without git)."""
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "experiments"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return c + (" (uncommitted changes)" if dirty else "")
    except OSError:
        return ""


def plot_confusion(oof, path):
    """Confusion figure (PNG) of the out-of-fold predictions: rows = reference class, columns = predicted class.
    Each cell shows the share of the reference class (each row sums to 1) and, in brackets, the pixel count."""
    import matplotlib
    matplotlib.use("Agg")                                                # draw to a file only (no screen needed)
    import matplotlib.pyplot as plt
    # reindex keeps a full 2 x 2 matrix even if one class is never predicted
    cm = pd.crosstab(oof["label"], oof["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_numpy()
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)                 # share of each true class
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    names = [CLASS_NAMES[c].capitalize() for c in CLASSES]
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{share[i, j]:.2f}\n({cm[i, j]:,})", ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.6 else "black")
    ax.set_xticks(range(N_CLASSES), names, fontsize=8)
    ax.set_yticks(range(N_CLASSES), names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_run(out_dir, df, proba, settings, log, extra_tables):
    """Write the out-of-fold predictions, metrics with CI, metrics per group, confusion figure and the run config.
    proba: [N, 2] out-of-fold class probabilities in the order of df.

    Other inputs: out_dir (output folder), df (pixel table), settings (dict for run_config.json), log, and
    extra_tables ({file name: table}, e.g. chosen_params.csv and the importance tables)."""
    oof = df[["season", "sample_idx", "label", "parcel_key", "parcel_id", "fold", "block_id", "zone", "tile_id",
              "x", "y"]].copy()
    for i, c in enumerate(CLASSES):
        oof[f"p_{CLASS_NAMES[c]}"] = proba[:, i].astype(np.float32)     # p_irrigated, p_rainfed
    oof["pred"] = np.array(CLASSES)[proba.argmax(1)]                     # predicted class = the larger probability
    oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    metrics = score(oof, 100 if QUICK_TEST else N_BOOT)                  # 100 draws are enough for a quick check
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    score_groups(oof).to_csv(out_dir / "metrics_by_group.csv", index=False)
    for name, table in extra_tables.items():
        table.to_csv(out_dir / name, index=False)
    plot_confusion(oof, out_dir / "confusion.png")
    (out_dir / "run_config.json").write_text(json.dumps({
        **settings, "git_commit": git_commit(), "finished": time.strftime("%Y-%m-%d %H:%M"),
        "machine": platform.node(), "pixels": len(oof), "quick": QUICK_TEST}, indent=2, default=str))
    m = metrics.set_index("metric")
    for k in ["macro_f1", "f1_rainfed"]:
        log.info(f"{k}: {m.loc[k, 'value']:.3f} [{m.loc[k, 'ci_low']:.3f}, {m.loc[k, 'ci_high']:.3f}]")
    log.info(f"Saved {out_dir}")


# =====================================================================================================================
# 7. Main
# =====================================================================================================================
# Puts the parts together: build the feature table once, then for each model run the 5 rounds of the 5-fold spatial
# cross-validation (choose hyperparameters on the validation fold, predict the test fold), collect the out-of-fold
# predictions of all pixels and save the metrics. See the step-by-step list at the top of the file.
def main():
    """Run E01: random forest and gradient boosting on the flattened Sentinel-2 series, one output folder each."""
    df, X, info = load_samples(REGION, quick=QUICK_TEST)                 # labelled pixels of both years
    # [N, 12, 19] -> s2_series [N, 12, 12] -> fill_time [N, 12, 12] -> add_indices [N, 12, 14] -> reshape [N, 168];
    # reshape(len(df), -1): keep N rows, -1 = put all remaining values (12 x 14) in one row per pixel
    feats = add_indices(fill_time(s2_series(X, info))).reshape(len(df), -1)   # [N, 12 months x 14] = [N, 168]
    y, folds = df["label"].to_numpy(), df["fold"].to_numpy()             # class (1 / 2) and spatial fold (0-4)
    for name in MODELS:                                                  # "rf", then "hgb"
        out_dir = results_dir(name)
        log = get_logger(out_dir)
        log.info(f"E01 {REGION} {name}: {len(df):,} pixels, {feats.shape[1]} features")
        # each pixel gets its probabilities from the one round in which its fold was the test fold, i.e. from a model
        # that never saw it (out-of-fold predictions); after 5 rounds every row is filled
        proba = np.zeros((len(df), N_CLASSES), dtype=np.float32)         # filled fold by fold (out-of-fold)
        chosen, imp_rows = [], []
        for k, train_f, val_f, test_f in rounds():                       # 5 rounds
            tr, va, te = np.isin(folds, train_f), folds == val_f, folds == test_f   # pixel masks of the 3 roles
            # the median comes from the training folds only, so no information from the validation or test fold
            # leaks into the features; it is recomputed in every round because the training folds change
            med = np.nanmedian(feats[tr], axis=0)                        # training median of every feature: [168]
            # med [168] is broadcast over all N rows; after this x [N, 168] has no NaN left
            x = np.where(np.isnan(feats), med, feats)                    # bands never observed -> training median
            best = (-1, None, None)                                      # (validation macro-F1, params, model)
            for params in grid(name):                                    # try every hyperparameter set
                t0 = time.time()
                m = make_model(name, params).fit(x[tr], y[tr])           # train on the 3 training folds
                f1 = macro_f1(y[va], m.predict_proba(x[va]))             # score on the validation fold
                log.info(f"  round {k + 1} {params}: validation macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)")
                if f1 > best[0]:
                    best = (f1, params, m)                               # keep the best so far
            # predict_proba gives [n_test, 2]: probability of irrigated (column 0) and rainfed (column 1), summing to 1
            proba[te] = best[2].predict_proba(x[te])                     # the best model predicts the test fold
            chosen.append({"round": k + 1, "test_fold": test_f, "val_fold": val_f, "val_macro_f1": best[0], **best[1]})
            if IMPORTANCE and name == "rf":                              # which months / bands matter (rf only)
                # a subsample keeps the 26 extra predictions per round affordable; SEED + k = reproducible, but a
                # different sample in every round
                rng = np.random.default_rng(SEED + k)
                idx = np.flatnonzero(te)
                idx = rng.choice(idx, min(IMPORTANCE_PIXELS, len(idx)), replace=False)   # a sample of test pixels
                imp_rows.append({"round": k + 1, **permutation_importance(best[2], x[idx], y[idx], rng)})
        tables = {"chosen_params.csv": pd.DataFrame(chosen)}
        if imp_rows:                                                     # mean and std of the importance over rounds
            # [5 rounds, 26 groups] -> mean and std per group -> one row per group (columns group, mean, std)
            imp = pd.DataFrame(imp_rows).drop(columns="round").agg(["mean", "std"]).T.reset_index(names="group")
            # month groups are named m01 .. m12; all other groups are bands / indices
            tables["importance_month.csv"] = imp[imp["group"].str.match(r"m\d\d")]
            tables["importance_band.csv"] = imp[~imp["group"].str.match(r"m\d\d")]
        settings = {"experiment": "E01", "region": REGION, "model": name, "features": "12 months x (12 S2 bands + NDVI + NDWI)",
                    "grid": RF_GRID if name == "rf" else HGB_GRID, "rf_trees": RF_TREES, "hgb_max_iter": HGB_MAX_ITER,
                    "seed": SEED}
        save_run(out_dir, df, proba, settings, log, tables)


if __name__ == "__main__":
    main()
