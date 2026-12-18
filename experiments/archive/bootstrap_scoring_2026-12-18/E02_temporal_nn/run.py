"""
E02_temporal_nn/run.py  —  E02: temporal neural network (TempCNN) on the Sentinel-2 pixel time series
======================================================================================================

Packages: numpy, pandas, scikit-learn, torch, matplotlib.

Question: does a temporal neural network beat the classical baseline (E01) on the same pixels and input?
Two classes: irrigated, rainfed (the surveyed parcel pixels).

How the script works, step by step (what main() runs, in order)
---------------------------------------------------------------
1. load_samples()   labelled pixels of both agricultural years -> table df (one row per pixel: label, fold, block,
                    zone ...) and raw series X [N pixels, 12 months, 19 values] int16 (12 S2 bands, S2_NCLEAR,
                    6 Sentinel-1 values). Only pixels with a class (1 / 2) and a spatial fold are kept.
2. s2_series()      keep the 12 Sentinel-2 bands -> [N, 12, 12] float32; months without a clear observation -> NaN.
3. fill_time()      fill the NaN months by linear interpolation in time -> [N, 12, 12] (same series as E01, so the
                    two experiments differ only in the model).
4. add_indices()    append NDVI and NDWI per month -> [N, 12 months, 14 channels]: the network input.
5. rounds()         5-fold spatial cross-validation (20 km blocks): in each of the 5 rounds 3 folds train,
                    1 fold validates (early stopping), 1 fold is tested; every fold is tested once.
   Per round:       standardiser() (mean / std of the training pixels only, so no information from the test fold
                    leaks into the inputs) -> class_weights() (rainfed is rare) -> train_pixel_model() with
                    TempCNN, 3 times with different seeds -> predict_proba() on the test fold -> mean over seeds.
6. save_run()       the out-of-fold predictions [N, 2] (each pixel predicted by the model that never saw its fold)
                    -> score() macro-F1 etc. with 95% block-bootstrap confidence intervals, metrics per year / zone,
                    confusion figure, run_config.json, training_history.csv.

Model
-----
TempCNN (Pelletier et al. 2019): 3 x Conv1d(64, k=5) + BN + ReLU + dropout over the 12 months, dense 256,
output 2 classes. Each pixel is classified on its own (no neighbours).
A Conv1d ("1-D convolution") slides a small window of 5 consecutive months along the series; each of its 64
filters is a learned temporal pattern (e.g. "NDVI rises then falls within 5 months"), and its output says how
strongly that pattern is present around each month. Stacking 3 such layers lets later filters combine earlier ones.
Input per month: 12 Sentinel-2 bands + NDVI + NDWI (14 channels), the gap-filled series of E01, standardised per
channel with the training pixels of the round; values still missing after gap filling -> 0 (= the training mean).
(The pixel L-TAE variant of earlier versions is on hold and not part of this script.)

Training: AdamW (lr 1e-3, weight decay 1e-4), class-weighted cross-entropy, batch 512, early stopping on the
validation fold's macro-F1 (patience 10, at most 100 epochs); N_SEEDS seeds per round (the seed also sets the
initial weights), the out-of-fold probability is the mean over the seeds. Same 5-fold spatial cross-validation and metrics as E01.

Output: experiments/E02_temporal_nn/results/<region>/tempcnn/  (as E01, plus training_history.csv)

Run (GPU)
---------
    python experiments/E02_temporal_nn/run.py
    # cluster: sbatch --export=ALL,SCRIPT=experiments/E02_temporal_nn/run.py,EXPERIMENT_REGION=morocco jobs/step_gpu.sbatch
"""
import json
import logging
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def env_setting(name, default):
    """A setting can be overridden from the job (sbatch --export=EXPERIMENT_<NAME>=...); otherwise the default."""
    v = os.environ.get(f"EXPERIMENT_{name}")               # e.g. EXPERIMENT_REGION=utah
    if v is None or v == "":
        return default                                      # not set: use the value written below
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")            # "1" / "true" -> True
    return type(default)(v) if default is not None else v  # convert to the type of the default (str, int, float)



# The settings of the run. Everything that can change between runs is here, at the top of the script (no
# command-line arguments). REGION and QUICK_TEST can also be set from the cluster job via env_setting().
# The training values (learning rate, batch size, patience ...) are the ones listed in the docstring above.
# ================================ SETTINGS ================================
EXP_DIR = Path(__file__).resolve().parent                  # experiments/E02_temporal_nn/
ROOT = Path(__file__).resolve().parents[2]                 # project folder
REGION = env_setting("REGION", "morocco")                  # "morocco" (first) | "utah" (later)
MODEL = "tempcnn"
# A network's result depends on its random initial weights and on the random order of the pixels; training 3 times
# with different seeds and averaging the probabilities makes the result less dependent on one lucky / unlucky run.
N_SEEDS = 3                                                # seeds SEED, SEED + 1000, SEED + 2000
SEED = 42
# LR: learning rate, the size of each weight update. WEIGHT_DECAY: small pull of all weights towards 0 (limits
# overfitting). BATCH_SIZE: pixels used for one weight update.
LR, WEIGHT_DECAY, BATCH_SIZE = 1e-3, 1e-4, 512
# One epoch = one pass over all training pixels. Early stopping: training ends when the validation macro-F1 has not
# improved for PATIENCE epochs, because further epochs would only fit the training pixels more closely (overfitting).
EPOCHS, PATIENCE = 100, 10                                 # stop after 10 epochs without a better validation F1
QUICK_TEST = env_setting("QUICK_TEST", False)              # True: 20,000 pixels, 1 seed, 3 epochs (to test the code)
# ==========================================================================

# fixed definitions (the same in every experiment)
CLASSES = [1, 2]                                           # label codes: 1 irrigated, 2 rainfed
CLASS_NAMES = {1: "irrigated", 2: "rainfed"}
N_CLASSES = len(CLASSES)
SEASONS = {"morocco": ["2023/24", "2024/25"], "utah": ["2023/24"]}      # agricultural years used per region
N_FOLDS = 5                                                # spatial folds (02_make_spatial_folds.py)
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
N_BOOT = 1000                                              # bootstrap draws for the confidence intervals
BOOT_SEED = 2024                                           # same draws in every experiment -> paired comparisons

# Where the network runs: an NVIDIA GPU ("cuda", on the cluster), an Apple GPU ("mps", on a Mac), otherwise the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

if QUICK_TEST:                                             # small, fast version of the whole run
    N_SEEDS, EPOCHS, PATIENCE = 1, 3, 2


# Part 1 reads the labelled pixels prepared earlier (data_training_prep) for each agricultural year and joins the
# years into one table and one array. Row i of the table and row i of the array are the same pixel. The table
# carries the label and the spatial fold / 20 km block of each pixel; the array carries its monthly values.
# =====================================================================================================================
# 1. Labelled pixels
# =====================================================================================================================
def load_samples(region, quick=False, seed=42):
    """Pixel table df (one row per labelled pixel) and the pixel series X [N, 12 months, 19 bands] int16.
    The pixel files come from data_training_prep/06_make_pixel_samples.py, one folder per agricultural year.

    Inputs: region ("morocco" | "utah"); quick=True keeps 20,000 random pixels (seeded, so always the same ones).
    Returns: df (pandas table, N rows), X (numpy [N, 12, 19] int16, values as stored: reflectance x 10,000 for S2)
    and info (dict from samples_info.json: names of the 19 values per month, nodata value, first month).
    Pixels without a spatial fold (fold < 0) or with a label other than 1 / 2 are dropped, because they can be
    neither trained nor tested in the 5-fold spatial cross-validation."""
    dfs, xs, info = [], [], None
    for season in SEASONS[region]:                                       # e.g. "2023/24", then "2024/25"
        d = ROOT / "outputs" / region / "data_training_prep" / "04_pixel_samples" / season.replace("/", "-")
        if not (d / "pixels.parquet").exists():
            raise SystemExit(f"{d}/pixels.parquet not found: run data_training_prep/06_make_pixel_samples.py "
                             f"for {region} {season} first")
        df = pd.read_parquet(d / "pixels.parquet")                       # label, parcel, fold, block, zone, tile, row/col ...
        # mmap_mode="r": the file is opened without reading it all into memory; only the rows used are read
        x = np.load(d / "pixels_X.npy", mmap_mode="r")                   # [N, 12, 19]: 12 S2 bands, S2_NCLEAR, 6 S1 values
        info = json.loads((d / "samples_info.json").read_text())         # band names, nodata value, first month
        df["season"] = season                                            # which year the pixel belongs to
        df["sample_idx"] = np.arange(len(df))                            # its row in that year's pixels.parquet
        keep = (df["fold"].to_numpy() >= 0) & df["label"].isin(CLASSES).to_numpy()   # drop pixels without a fold
        dfs.append(df[keep])
        xs.append(np.asarray(x[keep]))                                   # load the kept rows into memory
    df = pd.concat(dfs, ignore_index=True)                               # both years in one table
    X = np.concatenate(xs)                                               # [N (both years), 12, 19], same row order
    if quick and len(df) > 20000:                                        # quick test: 20,000 random pixels
        # 20,000 distinct row numbers, sorted so the rows keep their original order
        pick = np.sort(np.random.default_rng(seed).choice(len(df), 20000, replace=False))
        df, X = df.iloc[pick].reset_index(drop=True), X[pick]
    df["parcel_key"] = df["season"] + "|" + df["parcel_id"].astype(str)  # unique parcel id across the years
    return df, X, info


# Part 2 turns the raw array into the network input: the 12 Sentinel-2 bands, cloudy / empty months filled in
# time, plus NDVI and NDWI. Result: [N pixels, 12 months, 14 channels] float32. This is the same input as the
# baseline E01; TempCNN keeps the month axis and reads it as an ordered sequence of months.
# =====================================================================================================================
# 2. Features: Sentinel-2 series, gap filling, NDVI / NDWI
# =====================================================================================================================
def s2_series(X, info):
    """[N, 12, 12] float32 reflectance x 10,000 of the 12 Sentinel-2 bands; NaN where the month has no clear
    observation (no clear scene in the month, or a nodata value).

    Input: X [N, 12, 19] int16 and info (band names, nodata value). The Sentinel-1 values and S2_NCLEAR are not
    part of the output; S2_NCLEAR (number of clear observations in the month) is only used to find empty months.
    NaN marks "unknown" so that fill_time() can replace it; float32 is needed because int16 cannot hold NaN."""
    mb = info["month_bands"]                                             # names of the 19 values per month
    s = X[:, :, [mb.index(b) for b in S2_BANDS]].astype(np.float32)      # keep the 12 S2 bands
    bad = (s == info["nodata"]).any(axis=2)                              # [N, 12] month with a nodata band
    if "S2_NCLEAR" in mb:
        bad |= X[:, :, mb.index("S2_NCLEAR")] <= 0                       # or no clear observation in that month
    s[bad] = np.nan                                                      # the whole month becomes missing
    return s                                                             # (a [N, 12] mask indexes all 12 bands)


def fill_time(a):
    """Fill the missing months of a [N, T, C] array by linear interpolation in time. Missing first / last months
    take the nearest observed month; a pixel never observed in a band stays NaN.

    Input / output: [N, 12, 12] float32 (output same shape). Example for one pixel and band, months 3-5:
    month 3 = 1000, month 4 = NaN, month 5 = 2000 -> month 4 becomes 1500. All pixels are filled at once with
    numpy array operations (no loop over pixels), which matters for several hundred thousand pixels.
    Why: the network needs a value for every month; a linear fill is a simple, neutral guess for a cloudy month."""
    n, t, c = a.shape                                                    # pixels, months (12), bands (12)
    steps = np.arange(t, dtype=np.float32)[None, :, None]               # month index 0 .. 11
    valid = ~np.isnan(a)                                                 # [N, 12, 12] True where observed
    # Running maximum along the months: observed months carry their own index, missing ones -1, so each month gets
    # the index of the latest observed month up to it (-1 if none). The "next" index is the same done backwards
    # ([:, ::-1] reverses the month axis) with a running minimum, missing months carrying t (= 12, "none").
    prev = np.maximum.accumulate(np.where(valid, steps, -1), axis=1)     # last observed month at or before each month
    nxt = np.minimum.accumulate(np.where(valid, steps, t)[:, ::-1], axis=1)[:, ::-1]   # next observed month
    # take_along_axis picks, per pixel and band, the value at the given month index (clip keeps -1 / 12 in range;
    # those cases are handled by hp / hn below)
    pv = np.take_along_axis(a, np.clip(prev, 0, t - 1).astype(int), axis=1)   # value at the previous observation
    nv = np.take_along_axis(a, np.clip(nxt, 0, t - 1).astype(int), axis=1)    # value at the next observation
    hp, hn = prev >= 0, nxt < t                                          # is there an observation before / after?
    w = (steps - prev) / np.maximum(nxt - prev, 1)                       # position between the two (0 .. 1)
    filled = np.where(hp & hn, pv + (nv - pv) * w,                      # between two observations: interpolate
                      np.where(hp, pv, np.where(hn, nv, np.nan)))        # at the ends: copy the nearest; none: NaN
    return np.where(valid, a, filled).astype(np.float32)                 # observed months are kept as they are


def add_indices(series):
    """Append NDVI (B8, B4) and NDWI (B3, B8; McFeeters 1996) per month: [N, T, 12] -> [N, T, 14].

    NDVI = (B8 - B4) / (B8 + B4); NDWI (McFeeters) = (B3 - B8) / (B3 + B8). Both range from -1 to 1. The network
    could in principle learn such band ratios itself, but giving them directly is cheap and matches the E01 input.
    Channel order of the output: the 12 bands of S2_BANDS, then NDVI (channel 12), then NDWI (channel 13)."""
    b = {name: series[:, :, i] for i, name in enumerate(S2_BANDS)}      # band name -> [N, 12] array
    with np.errstate(divide="ignore", invalid="ignore"):                 # 0 / 0 gives NaN without a warning
        ndvi = (b["B8"] - b["B4"]) / (b["B8"] + b["B4"])                 # green vegetation
        ndwi = (b["B3"] - b["B8"]) / (b["B3"] + b["B8"])                 # open water / wetness (green vs NIR)
    # ndvi[..., None] turns [N, 12] into [N, 12, 1] so it can be joined to the bands along the channel axis
    return np.concatenate([series, ndvi[..., None], ndwi[..., None]], axis=2).astype(np.float32)


# Part 3 defines which folds play which role in each round. The folds are groups of whole 20 km blocks, so training
# and test pixels are always far apart: a test pixel's neighbours (same parcel, similar fields) are never in training,
# which would otherwise make the scores too optimistic. The validation fold is used only to decide when to stop.
# =====================================================================================================================
# 3. Validation rounds
# =====================================================================================================================
def rounds():
    """5-fold spatial cross-validation: (round, training folds, validation fold, test fold). Round k tests fold k,
    validates on fold k+1 and trains on the other 3; over 5 rounds every fold is tested once (the fold rotation of
    the PASTIS benchmark, Garnot & Landrieu 2021).

    Yields 5 tuples, e.g. round 0: (0, [2, 3, 4], 1, 0); round 4: (4, [1, 2, 3], 0, 4)."""
    for k in range(N_FOLDS):
        val = (k + 1) % N_FOLDS                                          # % wraps around: after fold 4 comes fold 0
        yield k, [f for f in range(N_FOLDS) if f not in (k, val)], val, k


# Part 4 is the deep-learning part: input scaling, class weights, the TempCNN network, prediction and the training
# loop with early stopping. Training means: show the network batches of training pixels, measure how wrong its
# scores are (the loss), and adjust its weights a little to reduce that loss; repeat for many epochs. It hands a
# trained network to main(), which uses predict_proba() to get class probabilities for the test fold.
# =====================================================================================================================
# 4. Model and training
# =====================================================================================================================
def class_weights(y):
    """Loss weight per class, inversely proportional to its pixel count, mean 1: N / (2 * N_class).
    With 89% irrigated pixels: irrigated ~0.56, rainfed ~4.4, so a wrong rainfed pixel costs ~8x more.

    Input: labels y of the training pixels (1 / 2). Output: array [2] (irrigated, rainfed); 0 for an absent class.
    Why: without weights the network could reach a low loss by calling almost everything irrigated, and the rare
    rainfed class (the one macro-F1 also rewards) would be learnt poorly."""
    counts = np.array([(y == c).sum() for c in CLASSES], dtype=float)  # pixels per class
    return np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0.0)


def standardiser(train_values):
    """Per-channel mean / std over the training pixels (last axis = channel), ignoring NaN.

    Input: [n_train, 12, 14]. Output: mean [14] and std [14] float32 (one value per channel over all months).
    Used as (x - mean) / std, so every channel has mean 0 and std 1: reflectances (~0-10,000) and indices (-1..1)
    then have similar ranges, which helps the network train. Only training pixels are used, so nothing from the
    validation / test folds leaks into the model."""
    flat = train_values.reshape(-1, train_values.shape[-1])              # [n_train * 12 months, 14]
    mean, std = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
    std = np.where(std > 0, std, 1.0)                                    # a constant channel: no division by 0
    return mean.astype(np.float32), std.astype(np.float32)


class TempCNN(nn.Module):
    """Pelletier et al. (2019): 3 x (Conv1d k=5, BN, ReLU, dropout) over the months, flatten, dense + BN + ReLU +
    dropout, output. Input [B, 12 months, 14 channels] -> class scores [B, 2].

    B = number of pixels in a batch. Shapes through the network (B pixels):
      input            [B, 12, 14]  -> transposed to [B, 14 channels, 12 months]
      conv block 1     [B, 14, 12] -> [B, 64, 12]   64 filters, each spanning 5 months x 14 channels
      conv block 2     [B, 64, 12] -> [B, 64, 12]   filters now combine the 64 patterns of block 1
      conv block 3     [B, 64, 12] -> [B, 64, 12]
      flatten          [B, 64, 12] -> [B, 768]      (64 x 12); keeps when in the year each pattern occurs
      dense            [B, 768]    -> [B, 256]
      output           [B, 256]    -> [B, 2]        one score ("logit") per class; softmax turns them into
                                                    probabilities (see predict_proba)
    The scores are not probabilities yet: CrossEntropyLoss applies the softmax itself during training."""

    def __init__(self, d_in, n_months=12, n_classes=N_CLASSES, filters=64, kernel=5, dense=256, dropout=0.2):
        """d_in: number of input channels (14). The other arguments are the TempCNN sizes listed above.
        The weights are created here with random values; the random state is set by torch.manual_seed() in main()."""
        super().__init__()                                               # required set-up of a PyTorch nn.Module
        layers, c = [], d_in                                             # c: channels entering the next layer
        # One conv block = Conv1d -> BatchNorm1d -> ReLU -> Dropout:
        #   Conv1d(c, 64, 5): 64 learned filters slide over the months; padding=2 adds two zero months at each
        #     end, so 12 months in give 12 months out.
        #   BatchNorm1d: rescales each of the 64 outputs to mean 0 / std 1 over the batch (stabler, faster training).
        #   ReLU: keeps positive values, sets negative ones to 0 (makes the model non-linear).
        #   Dropout(0.2): during training sets a random 20% of the values to 0, so the network cannot rely on a
        #     few values only (reduces overfitting); switched off at prediction time.
        for _ in range(3):                                               # each layer looks at 5 neighbouring months
            layers += [nn.Conv1d(c, filters, kernel, padding=kernel // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                       nn.Dropout(dropout)]
            c = filters                                                  # blocks 2 and 3 take the 64 filter outputs
        self.conv = nn.Sequential(*layers)                               # the 3 blocks applied one after another
        # Head: Flatten [B, 64, 12] -> [B, 768]; Linear (fully connected) 768 -> 256 with BN, ReLU, dropout;
        # final Linear 256 -> 2 class scores.
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(filters * n_months, dense), nn.BatchNorm1d(dense),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(dense, n_classes))

    def forward(self, x):                                                # x [B, T, C]
        """Called by model(x): x [B, 12, 14] float32 -> class scores [B, 2]."""
        return self.head(self.conv(x.transpose(1, 2)))                   # Conv1d wants [B, C, T]


# @torch.no_grad(): PyTorch does not record the computations for gradients here (only needed for training), which
# saves memory and time.
@torch.no_grad()
def predict_proba(model, x, batch=4096):
    """Class probabilities [n, 2] (softmax of the scores), in batches of 4,096 pixels.

    Input: x [n, 12, 14] standardised float32 numpy array. Output: numpy [n, 2], columns (irrigated, rainfed),
    each row sums to 1. Batches keep the GPU memory use small; the result does not depend on the batch size
    because in eval mode batch norm uses the statistics stored during training."""
    model.eval()                                                         # no dropout, fixed batch-norm statistics
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(DEVICE)                 # numpy -> PyTorch tensor on the GPU / CPU
        # softmax over the last axis: scores (a, b) -> (e^a, e^b) / (e^a + e^b); e.g. (2.0, 0.0) -> (0.88, 0.12).
        # .cpu().numpy() brings the result back to a numpy array in main memory.
        out.append(torch.softmax(model(xb).float(), -1).cpu().numpy())
    return np.concatenate(out)                                           # [n, 2]


def train_pixel_model(model, x, y, train, val, weights, seed, log):
    """Train on rows `train`, early stopping on the macro-F1 of rows `val`. y holds classes 1 / 2.
    Returns the model with the weights of its best epoch and the training history.

    Inputs: model (a new TempCNN), x [N, 12, 14] standardised input of all pixels, y [N] labels 1 / 2, train / val
    row numbers (from the spatial folds), weights [2] from class_weights(), seed, logger.
    Output: (model, history); history is a list of dicts, one per epoch: epoch, mean training loss, val macro-F1.
    Why macro-F1 for early stopping: it is the headline metric and treats both classes equally, whereas the loss or
    the accuracy would be dominated by the many irrigated pixels. The test fold is never used here."""
    torch.manual_seed(seed)                                              # random state of dropout during training
    rng = np.random.default_rng(seed)                                    # order of the pixels in each epoch
    model = model.to(DEVICE)                                             # move the weights to the GPU / CPU
    # AdamW: a standard gradient-descent variant that adapts the step size per weight; weight_decay is applied as a
    # separate small shrinkage of the weights (the "W" in AdamW).
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Cross-entropy: -log(probability given to the true class), e.g. 0.9 -> 0.11, 0.1 -> 2.3; each pixel's value
    # is multiplied by its class weight and the batch loss is the weighted mean.
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))   # class-weighted
    y0 = (y - 1).astype(np.int64)                                        # classes 1 / 2 -> 0 / 1 for PyTorch
    # best: best validation macro-F1 so far; best_state: copy of the weights at that epoch; wait: epochs since then
    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()                                                    # training mode: dropout on, BN learns stats
        order, losses = rng.permutation(train), []                       # shuffle the training pixels
        for s in range(0, len(order), BATCH_SIZE):                       # one batch of 512 pixels at a time
            b = order[s:s + BATCH_SIZE]
            if len(b) < 2:
                continue                                                 # batch norm needs at least 2 pixels
            xb = torch.from_numpy(x[b]).to(DEVICE)                       # [512, 12, 14] (last batch smaller)
            loss = loss_fn(model(xb), torch.from_numpy(y0[b]).to(DEVICE))   # how wrong the scores are
            # The three standard PyTorch steps of one weight update:
            opt.zero_grad()                                              # clear the gradients of the previous batch
            loss.backward()                                              # gradients of the loss
            opt.step()                                                   # update the weights
            losses.append(loss.item())                                   # .item(): the loss as a plain Python number
        # predict_proba switches to eval mode; model.train() at the start of the next epoch switches back
        pv = predict_proba(model, x[val])                                # validation fold after this epoch
        # argmax(1): the class with the larger probability (0 / 1); macro-F1 = mean of the F1 of the two classes
        f1 = f1_score(y0[val], pv.argmax(1), labels=list(range(N_CLASSES)), average="macro", zero_division=0)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_macro_f1": float(f1)})
        if f1 > best:                                                    # better than every earlier epoch: keep it
            best, wait = f1, 0
            # state_dict(): all weights by name; clone() makes a real copy, since training keeps changing them
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if epoch % 10 == 0 or wait == 0:
            log.info(f"    epoch {epoch:3d} loss {np.mean(losses):.4f} val macro-F1 {f1:.4f}{' *' if wait == 0 else ''}")
        if wait >= PATIENCE:                                             # no improvement for PATIENCE epochs: stop
            break
    model.load_state_dict(best_state)                                    # go back to the best epoch
    return model, history


# Part 5 scores the out-of-fold predictions (same metrics as E01, so the results are directly comparable).
# Confidence intervals come from a block bootstrap: whole 20 km blocks are resampled, because neighbouring pixels
# are not independent and resampling single pixels would give intervals that are too narrow.
# =====================================================================================================================
# 5. Metrics with block-bootstrap confidence intervals
# =====================================================================================================================
def metrics_from_confusion(cm_pix):
    """cm_pix: 2 x 2 pixel confusion (rows = true class, columns = predicted class). Returns macro-F1 (headline),
    overall accuracy and F1 / precision / recall per class.

    Per class: precision = TP / (TP + FP) (of the pixels called this class, the share that are), recall =
    TP / (TP + FN) (of the pixels of this class, the share found), F1 = 2TP / (2TP + FP + FN) (their harmonic
    mean). Output: dict of floats, e.g. {"macro_f1": ..., "overall_accuracy": ..., "f1_rainfed": ...}."""
    out = {}
    tp = np.diag(cm_pix)                                                 # correct pixels per class
    fp, fn = cm_pix.sum(0) - tp, cm_pix.sum(1) - tp                      # false positives / negatives per class
    d = 2 * tp + fp + fn
    f1 = np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    out["macro_f1"] = float(f1.mean())                                   # mean of the F1 of irrigated and rainfed
    out["overall_accuracy"] = float(tp.sum() / max(cm_pix.sum(), 1))
    for i, c in enumerate(CLASSES):
        out[f"f1_{CLASS_NAMES[c]}"] = float(f1[i])
        out[f"precision_{CLASS_NAMES[c]}"] = float(prec[i])
        out[f"recall_{CLASS_NAMES[c]}"] = float(rec[i])
    return out


def block_confusions(oof, blocks):
    """One 2 x 2 confusion matrix per 20 km block: [n_blocks, 2, 2].

    Inputs: oof (table with block_id, label and pred, classes 1 / 2) and the list of block ids.
    Counting per block once lets the bootstrap in score() combine blocks by simply adding their matrices."""
    pos = {b: i for i, b in enumerate(blocks)}                           # block id -> position 0 .. n_blocks-1
    cm_pix = np.zeros((len(blocks), N_CLASSES, N_CLASSES))
    bi = oof["block_id"].map(pos).to_numpy()                             # block position of every pixel
    # np.add.at adds 1 at [block, true class, predicted class] for every pixel (repeated positions are all counted)
    np.add.at(cm_pix, (bi, oof["label"].to_numpy() - 1, oof["pred"].to_numpy() - 1), 1)   # count every pixel
    return cm_pix


def score(oof, n_boot=N_BOOT):
    """Point estimates and 95% CI. Pixels of one block are not independent, so the bootstrap resamples whole
    blocks: each draw picks n_blocks blocks with replacement and sums their confusion matrices.

    Input: oof table (label, pred, block_id), n_boot draws. Output: table with one row per metric: value (all
    pixels), ci_low / ci_high (2.5% and 97.5% of the bootstrap values = 95% confidence interval).
    The draws use BOOT_SEED, so every experiment resamples the same blocks and the intervals can be compared."""
    blocks = sorted(oof["block_id"].unique(), key=str)                   # fixed order -> reproducible draws
    cm_pix = block_confusions(oof, blocks)
    point = metrics_from_confusion(cm_pix.sum(0))                        # all pixels together
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.stack([np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
                      for _ in range(n_boot)])                           # [n_boot, n_blocks]: times each block is drawn
    # tensordot(w, cm_pix, 1): sum of the block matrices, each counted as often as it was drawn -> one [2, 2] matrix
    boot = pd.DataFrame([metrics_from_confusion(np.tensordot(w, cm_pix, 1)) for w in draws])
    rows = [{"metric": k, "value": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
            for k, v in point.items()]
    return pd.DataFrame(rows)


def score_groups(oof):
    """Point estimates per agricultural year and per zone.

    Output: table with one row per group (e.g. season 2023/24, or one zone): number of pixels and the metrics of
    metrics_from_confusion(). No confidence intervals here; they show whether the result holds in each subset."""
    rows = []
    for col in ["season", "zone"]:
        for value, g in oof.groupby(col):                                # g: the pixels of one year / one zone
            if col == "zone" and value == "":
                continue                                                 # pixels without a zone are skipped
            blocks = sorted(g["block_id"].unique(), key=str)
            m = metrics_from_confusion(block_confusions(g, blocks).sum(0))
            rows.append({"group": col, "value": value, "pixels": len(g), **m})
    return pd.DataFrame(rows)


# Part 6 writes everything to disk: the out-of-fold predictions, the metric tables, a confusion-matrix figure, the
# log and the run settings (with the code version), so every number in the thesis can be traced back to a run.
# =====================================================================================================================
# 6. Output
# =====================================================================================================================
def results_dir(run):
    """Output folder results/<region>/<run>/ (results_quick/ for a quick test, so test runs never overwrite real
    results); created if missing."""
    d = EXP_DIR / ("results_quick" if QUICK_TEST else "results") / REGION / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logger(out_dir):
    """Messages go to the screen and to run.log."""
    log = logging.getLogger(str(out_dir))
    log.setLevel(logging.INFO)
    log.handlers.clear()                                                 # drop handlers of an earlier call (no doubles)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(Path(out_dir) / "run.log", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def git_commit():
    """Code version of the run (written to run_config.json): short git commit id, plus a note if files in
    experiments/ were changed after that commit. Empty if git is not available."""
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "experiments"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return c + (" (uncommitted changes)" if dirty else "")
    except OSError:
        return ""


def plot_confusion(oof, path):
    """Confusion-matrix figure (PNG) of the out-of-fold predictions: rows = reference class, columns = predicted.
    Each cell shows the share of its row (e.g. recall of rainfed on the diagonal) and, in brackets, the pixel count."""
    import matplotlib
    matplotlib.use("Agg")                                                # draw to a file, no screen (cluster nodes)
    import matplotlib.pyplot as plt
    # crosstab counts pixels per (label, pred); reindex makes it a full 2 x 2 even if a class is never predicted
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

    Files in out_dir: oof_predictions.parquet (one row per pixel: ids, label, p_irrigated, p_rainfed, pred),
    metrics.csv (with 95% block-bootstrap CI), metrics_by_group.csv, the extra_tables (here training_history.csv),
    confusion.png and run_config.json (settings, git commit, date, machine). Quick tests use 100 bootstrap draws."""
    oof = df[["season", "sample_idx", "label", "parcel_key", "parcel_id", "fold", "block_id", "zone", "tile_id",
              "x", "y"]].copy()
    for i, c in enumerate(CLASSES):
        oof[f"p_{CLASS_NAMES[c]}"] = proba[:, i].astype(np.float32)     # p_irrigated, p_rainfed
    oof["pred"] = np.array(CLASSES)[proba.argmax(1)]                     # predicted class = the larger probability
    oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    metrics = score(oof, 100 if QUICK_TEST else N_BOOT)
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


# Part 7 runs the whole experiment: build the input once, then for each of the 5 rounds of the spatial
# cross-validation standardise, train 3 seeds of TempCNN and predict the test fold. After the 5 rounds every pixel
# has one out-of-fold prediction, which is scored and saved.
# =====================================================================================================================
# 7. Main
# =====================================================================================================================
def main():
    """Run E02 for REGION: input -> 5 rounds x N_SEEDS trainings -> out-of-fold probabilities -> save_run()."""
    df, X, info = load_samples(REGION, quick=QUICK_TEST)                 # labelled pixels of both years
    series = add_indices(fill_time(s2_series(X, info)))                  # [N, 12 months, 14 channels]
    y, folds = df["label"].to_numpy(), df["fold"].to_numpy()             # class (1 / 2) and spatial fold (0-4)
    out_dir = results_dir(MODEL)
    log = get_logger(out_dir)
    log.info(f"E02 {REGION} {MODEL}: {len(df):,} pixels, device {DEVICE}")
    proba = np.zeros((len(df), N_CLASSES), dtype=np.float32)             # filled fold by fold (out-of-fold)
    history = []
    for k, train_f, val_f, test_f in rounds():                           # 5 rounds
        tr, va, te = (np.flatnonzero(np.isin(folds, train_f)), np.flatnonzero(folds == val_f),
                      np.flatnonzero(folds == test_f))                   # row numbers of the 3 roles
        mean, std = standardiser(series[tr])                             # statistics of the training pixels only
        # [N, 12, 14] - [14]: numpy applies the 14 channel means to every pixel and month ("broadcasting").
        # A value still NaN (pixel never observed in that band) becomes 0, i.e. the training mean of the channel:
        # a neutral value that adds no signal, since the network cannot compute with NaN.
        x = np.nan_to_num((series - mean) / std, nan=0.0).astype(np.float32)   # standardise; still missing -> 0
        w = class_weights(y[tr])                                         # [2]: e.g. ~0.56 irrigated, ~4.4 rainfed
        probs = []                                                       # one [n_test, 2] array per seed
        for s in range(N_SEEDS):                                         # 3 trainings with different initial weights
            seed = SEED + 1000 * s
            log.info(f"  round {k + 1} seed {seed}: train {len(tr):,} | val {len(va):,} | test {len(te):,}")
            torch.manual_seed(seed)                                       # initial weights from the seed
            # a new, untrained TempCNN with x.shape[2] = 14 input channels, trained on this round's folds
            model, hist = train_pixel_model(TempCNN(x.shape[2]), x, y, tr, va, w, seed, log)

            # TempCNN(x.shape[2])	A new, untrained TempCNN network. x.shape[2] = 14 tells it how many values each month has (12 bands + NDVI + NDWI). Its ~244,000 weights are random, set by torch.manual_seed(seed) just before.	network object
            # x	The standardised input of all pixels (every fold), as computed in this round.	[~474,000 pixels, 12 months, 14 channels], float32
            # y	The true class of every pixel: 1 = irrigated, 2 = rainfed.	[~474,000], e.g. [1, 1, 2, 1, …]
            # tr	Row numbers of the training pixels (3 folds). Only these rows are used to update the weights.	e.g. [1, 3, 5, 6, 8, 9, …], about 60% of the pixels
            # va	Row numbers of the validation pixels (1 fold). Never used to update weights; used after each epoch to measure macro-F1, pick the best epoch and decide when to stop.	e.g. [2, 7, …], about 20%
            # w	The class weights for the loss, from this round's training labels.	[0.56, 4.4] (irrigated, rainfed)
            # seed	42, 1042 or 2042. Inside the function it fixes the random shuffle order of the training pixels each epoch (and dropout), so the run can be repeated exactly.	42
            # log	The logger. It writes lines like epoch 12 loss 0.31 val macro-F1 0.91 * to the screen and the log file.	logger object



            history += [dict(h, round=k + 1, seed=seed) for h in hist]  # tag each epoch with round and seed
            probs.append(predict_proba(model, x[te]))                    # this seed's prediction of the test fold
        # [N_SEEDS, n_test, 2] -> [n_test, 2]; e.g. rainfed probabilities 0.62, 0.48, 0.55 -> 0.55 (rainfed wins)
        proba[te] = np.mean(probs, axis=0)                               # mean over the seeds
    # settings written to run_config.json ("ltae": None records that the L-TAE variant was not used)
    settings = {"experiment": "E02", "region": REGION, "model": MODEL, "n_seeds": N_SEEDS, "lr": LR,
                "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "patience": PATIENCE,
                "ltae": None, "input": "12 months x (12 S2 bands + NDVI + NDWI)"}
    save_run(out_dir, df, proba, settings, log, {"training_history.csv": pd.DataFrame(history)})


if __name__ == "__main__":
    main()
