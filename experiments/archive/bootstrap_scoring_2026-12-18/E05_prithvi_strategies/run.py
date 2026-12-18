"""
E05_prithvi_strategies/run.py  —  E05: Prithvi frozen vs LoRA vs fully fine-tuned vs trained from scratch, with fewer labels
===========================================================================================================================

Self-contained: this file holds every line the experiment runs (no project imports), so it can be read top to
bottom. Packages: numpy, pandas, torch, terratorch, rasterio, matplotlib.

Questions
---------
1. How do the four training strategies behave (loss and F1 per epoch, overfitting)?
2. What does training the encoder (LoRA adapters or every weight) cost and add over the frozen encoder of E04?
3. Does fine-tuning beat the frozen encoder and the same network trained from scratch, does the parameter-efficient
   LoRA keep the gain of full fine-tuning, and do the answers change with the number of labelled parcels
   (10 / 25 / 50 / 100% of the training parcels)?

How the script works, step by step
----------------------------------
The __main__ block calls run_tile_experiment(run_name, build, settings), which runs these steps in order:
1. load_samples: reads the labelled pixel table df (one row per pixel: label, parcel, fold, 20 km block, tile_id,
   row/col in the tile) and the pixel series X [N pixels, 12 months, 19 bands]. Only df is really used here
   (tile position and label of each pixel); the images come from the tile files in step 3.
2. rounds: 5-fold spatial cross-validation. Each round gives 3 training folds, 1 validation fold, 1 test fold;
   the folds are rotated so every fold is tested once. Spatial folds (made of 20 km blocks) keep the test pixels
   away from the training pixels, so the score is not inflated by neighbouring, near-identical pixels.
3. label_subset (only if FRACTION < 1): keeps the labels of 10 / 25 / 50% of the training parcels per class
   -> boolean mask keep [N]. TileDataset then serves one tile at a time: image x [12 months, 12 bands, 128, 128]
   (NaN = no clear observation) and target [128, 128] (0 irrigated, 1 rainfed, -1 ignored).
4. build -> PrithviSegmenter: a new model per round and seed, set up for STRATEGY (which weights are trainable).
   Forward pass: x [B, 12, 12, 128, 128] -> 6 Prithvi bands, standardised -> Prithvi, 4 months per pass
   -> patch features [B, 12, 1024, 8, 8] -> L-TAE over the months -> [B, 256, 8, 8] -> 4-scale pyramid
   -> UPerNet -> class scores [B, 2, 32, 32] -> bilinear upsampling -> [B, 2, 128, 128].
5. train_tile_model: AdamW with masked class-weighted cross-entropy, learning-rate warm-up, gradient clipping and
   early stopping on the validation macro-F1 (mean of the F1 of irrigated and rainfed). Returns the model of the
   best epoch and the per-epoch history (losses, F1).
6. predict_tiles on the test fold: class probabilities [n test pixels, 2], read from the predicted 128 x 128 map
   at each labelled pixel's (row, col). The 3 seeds are averaged. After 5 rounds every pixel has an out-of-fold
   prediction (made by a model that never saw its fold).
7. save_run -> score: macro-F1, per-class F1 / precision / recall with 95% confidence intervals from a block
   bootstrap (whole 20 km blocks resampled, because neighbouring pixels are not independent); files are written
   to the results folder.

How a tile model uses the pixel labels
--------------------------------------
The model sees a whole 128 x 128 px tile (1.28 km, 12 months) and gives class scores for every pixel. The labels
are the same sampled pixels as in E01-E04 (at most 100 inner pixels per parcel): they are written into a
128 x 128 target map that is -1 (ignored) everywhere else, so the loss is computed only at those pixels. The
out-of-fold prediction of a pixel is read from the prediction of its tile at its (row, col).

Model (the same network in every run)
-------------------------------------
Encoder  Prithvi-EO-2.0-300M-TL (ViT-Large, 24 blocks, 1024-d, 16 px patches; B2 B3 B4 B8A B11 B12; 4 months per
         pass with date and location), output of the last block: an 8 x 8 patch grid per month
Head     L-TAE over the 12 months at every patch position -> 4-scale pyramid (x4, x2, x1, x1/2; ViTDet / the
         Feature2Pyramid neck of PANGAEA) -> UPerNet -> class scores on 32 x 32, bilinear to 128 x 128 (as E04)

Strategies (STRATEGY)
---------------------
  frozen     pretrained encoder, locked (= E04); only the head is trained
  lora       pretrained encoder, locked; low-rank adapters (LoRA, Hu et al. 2021) on the attention (qkv) and MLP
             (fc1, fc2) layers of all 24 blocks, rank 16, alpha 32 (as Marti-Escofet et al. 2025 for Prithvi:
             about 5.5 M adapter weights); adapters and head trained, adapters at the head's learning rate
  finetune   pretrained encoder, every weight trained, with a 10x smaller learning rate than the head
  scratch    the same encoder with random initial weights, every weight trained
What LoRA does: a pretrained linear layer computes y = W x with a large, fixed weight matrix W (e.g. the qkv layer
of one block: 1024 inputs -> 3072 outputs, about 3.1 M numbers). LoRA keeps W locked and adds a small trainable
correction B A x, where A is [16 x 1024] and B is [3072 x 16] ("low rank" = the correction passes through only 16
numbers). That is 65,536 trainable numbers instead of 3.1 M for this layer, about 2%. B starts at zero, so at the
start the network is exactly the pretrained one; training then learns only how to nudge each layer.

What differs between the strategies in the code
  strategy   encoder weights trainable    encoder learning rate   head learning rate   encoder initial weights
  frozen     none                         -                       LR = 1e-4            pretrained
  lora       only the adapters A, B       1e-4                    1e-4                 pretrained
  finetune   all (~300 M)                 1e-5                    1e-4                 pretrained
  scratch    all (~300 M)                 1e-4                    1e-4                 random
The smaller learning rate for fine-tuning keeps the pretrained weights close to where they started; a large rate
can erase what pretraining learned. Everything else (head, data, loss, schedule, seeds) is identical.

Training share (FRACTION): 0.1, 0.25, 0.5 or 1.0 of the training-fold parcels (per class, nested draws; see
label_subset). Validation and test folds are always complete, so every run is scored on the same out-of-fold
pixels as E01-E04.

Training (identical for the four strategies): masked class-weighted cross-entropy, AdamW, weight decay 1e-4, batch 8
tiles, bfloat16, flips / rotations, 1 epoch linear warm-up, gradient clipping at norm 1, early stopping on the
validation macro-F1 (irrigated, rainfed) (patience 15, at most 60 epochs), 3 seeds per round.
Warm-up: during the first epoch the learning rate grows linearly from almost 0 to its full value, so the large,
random first gradients of the new head do not push the pretrained encoder weights far away. Gradient clipping:
if the length (norm) of the gradient vector of all trainable weights is above 1, it is scaled down to 1, which
limits the size of any single update and stabilises training of a large transformer.

Output: experiments/E05_prithvi_strategies/results/<region>/<strategy>_p<percent>/ (as E04, plus label_subset.csv
for fractions < 1). Figures and paired tests: experiments/E05_prithvi_strategies/report.py.

Run (GPU; one job per strategy and fraction, 16 jobs)
-----------------------------------------------------
    python experiments/E05_prithvi_strategies/run.py
    # cluster (frozen, finetune, scratch first; lora later):
    for s in frozen finetune scratch lora; do for f in 0.1 0.25 0.5 1.0; do
      sbatch --time=72:00:00 --export=ALL,SCRIPT=experiments/E05_prithvi_strategies/run.py,EXPERIMENT_REGION=morocco,EXPERIMENT_STRATEGY=$s,EXPERIMENT_FRACTION=$f jobs/step_gpu.sbatch
    done; done
First a quick test per strategy (EXPERIMENT_QUICK_TEST=1: 60 tiles, 2 epochs, 1 seed) to read the epoch time and
the GPU memory.
"""
import copy
import json
import logging
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def env_setting(name, default):
    """A setting can be overridden from the job (sbatch --export=EXPERIMENT_<NAME>=...); otherwise the default.
    Inputs: the setting name (e.g. "STRATEGY") and its default. Output: the value, converted to the default's type.
    This lets one script run all 16 strategy x fraction jobs without editing the file."""
    v = os.environ.get(f"EXPERIMENT_{name}")               # e.g. EXPERIMENT_REGION=utah
    if v is None or v == "":
        return default                                      # not set: use the value written below
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")            # "1" / "true" -> True
    return type(default)(v) if default is not None else v  # convert to the type of the default (str, int, float)


# Settings of the run. REGION, STRATEGY, FRACTION and QUICK_TEST can be changed per job through environment
# variables (env_setting); the rest is fixed so that the four strategies differ only in which encoder weights train
# and at which learning rate. All later parts read these constants.
# ================================ SETTINGS ================================
EXP_DIR = Path(__file__).resolve().parent                  # experiments/E05_prithvi_strategies/
ROOT = Path(__file__).resolve().parents[2]                 # project folder
REGION = env_setting("REGION", "morocco")                  # "morocco" (first) | "utah" (later)
STRATEGY = env_setting("STRATEGY", "frozen")               # "frozen" | "lora" | "finetune" | "scratch"
FRACTION = env_setting("FRACTION", 1.0)                    # share of the training parcels: 0.1 | 0.25 | 0.5 | 1.0
LR = 1e-4                                                  # head (L-TAE + pyramid + UPerNet); scratch: also the encoder
# learning rate of the trainable encoder weights: none for frozen; 10x smaller for finetune, so the pretrained
# weights change only slowly; random weights (scratch) and the new LoRA adapters learn at the head's rate
ENCODER_LR = {"frozen": None, "lora": 1e-4, "finetune": 1e-5, "scratch": 1e-4}.get(STRATEGY)   # trained encoder weights
# rank r = width of the adapter bottleneck (A: r x in, B: out x r); the correction B A x is multiplied by alpha / r
LORA_RANK, LORA_ALPHA = 16, 32                             # adapter rank and scaling (alpha / rank = 2)
LORA_TARGETS = ("qkv", "fc1", "fc2")                       # attention and MLP linear layers of every Prithvi block
WEIGHT_DECAY = 1e-4                                        # AdamW pulls every weight slightly towards 0
BATCH = 8                                                  # tiles per step (x 12 months through the encoder)
# early stopping: stop when the validation macro-F1 has not improved for 15 epochs (the model starts to overfit),
# at most 60 epochs; the weights of the best epoch are kept
EPOCHS, PATIENCE = 60, 15
WARMUP_EPOCHS = 1                                          # linear learning-rate warm-up
GRAD_CLIP = 1.0                                            # gradient norm
# 3 seeds: the result of one training depends on its random start (initial weights, batch order, flips); averaging
# 3 trainings makes the comparison between strategies less dependent on luck
N_SEEDS = 3                                                # seeds SEED, SEED + 1000, SEED + 2000
SEED = 42
SUBSET_SEED = 7                                            # parcel draw for FRACTION < 1 (the same for every strategy)
WORKERS = 8                                                # data-loading processes
QUICK_TEST = env_setting("QUICK_TEST", False)              # 60 tiles, 2 epochs, 1 seed
QUICK_TILES = 60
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

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
# mixed precision: most computations in 16-bit bfloat16 (half the memory, faster), the loss in 32-bit float
AMP = DEVICE == "cuda"                                     # bfloat16 mixed precision on the GPU

if QUICK_TEST:                                             # small, fast version of the whole run
    EPOCHS, PATIENCE, N_SEEDS, WORKERS, BATCH = 2, 1, 1, 0, 2


# =====================================================================================================================
# LABELLED PIXELS
# =====================================================================================================================
# Reads the labelled pixels: the same pixels and folds as E01-E04, so all experiments are scored on identical
# out-of-fold pixels and can be compared pair by pair. The tile model needs from this table only the label, the
# fold, the tile and the (row, col) of each pixel; it hands the table to the TileTable / TileDataset below.
def load_samples(region, quick=False, seed=42):
    """Pixel table df (one row per labelled pixel) and the pixel series X [N, 12 months, 19 bands] int16.
    The pixel files come from data_training_prep/06_make_pixel_samples.py, one folder per agricultural year.
    Inputs: region name; quick = True keeps 20,000 random pixels (seed). Outputs: df (with the added columns season,
    sample_idx, parcel_key), X and info (band names, nodata value, first month of the agricultural year).
    Pixels without a spatial fold or with a label other than irrigated / rainfed are dropped."""
    dfs, xs, info = [], [], None
    for season in SEASONS[region]:                                       # e.g. "2023/24", then "2024/25"
        d = ROOT / "outputs" / region / "data_training_prep" / "04_pixel_samples" / season.replace("/", "-")
        if not (d / "pixels.parquet").exists():
            raise SystemExit(f"{d}/pixels.parquet not found: run data_training_prep/06_make_pixel_samples.py "
                             f"for {region} {season} first")
        df = pd.read_parquet(d / "pixels.parquet")                       # label, parcel, fold, block, zone, tile, row/col ...
        # mmap_mode="r": the file is opened without reading it into memory; only the rows used later are read
        x = np.load(d / "pixels_X.npy", mmap_mode="r")                   # [N, 12, 19]: 12 S2 bands, S2_NCLEAR, 6 S1 values
        info = json.loads((d / "samples_info.json").read_text())         # band names, nodata value, first month
        df["season"] = season                                            # which year the pixel belongs to
        df["sample_idx"] = np.arange(len(df))                            # its row in that year's pixels.parquet
        keep = (df["fold"].to_numpy() >= 0) & df["label"].isin(CLASSES).to_numpy()   # drop pixels without a fold
        dfs.append(df[keep])
        xs.append(np.asarray(x[keep]))                                   # load the kept rows into memory
    df = pd.concat(dfs, ignore_index=True)                               # both years in one table
    X = np.concatenate(xs)
    if quick and len(df) > 20000:                                        # quick test: 20,000 random pixels
        pick = np.sort(np.random.default_rng(seed).choice(len(df), 20000, replace=False))
        df, X = df.iloc[pick].reset_index(drop=True), X[pick]
    # the same parcel id can occur in both years; "2023/24|1234" and "2024/25|1234" are two separate parcel-years
    df["parcel_key"] = df["season"] + "|" + df["parcel_id"].astype(str)  # unique parcel id across the years
    return df, X, info


# =====================================================================================================================
# VALIDATION ROUNDS
# =====================================================================================================================
# Defines which folds train, validate and test in each of the 5 rounds, and (for E05) which training parcels keep
# their label when only a share of the labels is used. Both are handed to run_tile_experiment, which builds the
# training, validation and test tile datasets from them.
def rounds():
    """5-fold spatial cross-validation: (round, training folds, validation fold, test fold). Round k tests fold k,
    validates on fold k+1 and trains on the other 3; over 5 rounds every fold is tested once (the fold rotation of
    the PASTIS benchmark, Garnot & Landrieu 2021).
    Example: round 0 -> train [2, 3, 4], validation 1, test 0; round 4 -> train [1, 2, 3], validation 0, test 4.
    The validation fold is used only for early stopping, never for the reported scores."""
    for k in range(N_FOLDS):
        val = (k + 1) % N_FOLDS                                          # % wraps around: fold 4 is validated by fold 0
        yield k, [f for f in range(N_FOLDS) if f not in (k, val)], val, k


def label_subset(df, train_mask, fraction, seed):
    """Rows of the training folds that keep their label when only `fraction` of the training parcels is used.
    Every parcel gets one fixed random number (seed); per class (irrigated, rainfed) the training parcels with the
    smallest numbers are kept, so a smaller share is always a subset of a larger one and the class shares stay as in
    the full set. Validation and test folds are not touched. Returns (keep [N] bool, one-row summary dict).
    Inputs: df (pixel table), train_mask [N] bool (pixels of the training folds), fraction (0.1 / 0.25 / 0.5 / 1),
    seed (SUBSET_SEED). Whole parcels are kept or dropped, never single pixels: field labels are collected parcel by
    parcel, so fewer labels in practice means fewer parcels, not fewer pixels per parcel.
    Example: 1,000 irrigated and 200 rainfed training parcels at fraction 0.1 -> the 100 irrigated and 20 rainfed
    parcels with the smallest random numbers; at 0.25 -> 250 and 50, which include those 100 and 20. The same
    seed for every strategy means frozen, lora, finetune and scratch see exactly the same labelled parcels."""
    lab, keys = df["label"].to_numpy(), df["parcel_key"].to_numpy()
    if fraction >= 1:
        keep = train_mask.copy()                                         # 100%: every training pixel
    else:
        all_keys = np.unique(keys)
        # numbers are drawn for all parcels (every fold), so a parcel has the same number in every round
        u = dict(zip(all_keys, np.random.default_rng(seed).random(len(all_keys))))   # one random number per parcel
        keep = np.zeros(len(df), dtype=bool)
        for c in (1, 2):                                                 # per class
            ks = np.unique(keys[train_mask & (lab == c)])                # training parcels of this class
            n = max(1, int(round(fraction * len(ks))))                   # how many to keep
            chosen = ks[np.argsort([u[k] for k in ks])][:n]              # the ones with the smallest numbers
            keep |= train_mask & np.isin(keys, chosen)                   # |= adds this class's kept pixels
    # summary for label_subset.csv: kept / all training parcels per class, kept pixels and tiles with a kept pixel
    summary = {"fraction": fraction}
    for c, name in ((1, "irrigated"), (2, "rainfed")):
        summary[f"parcels_{name}"] = len(np.unique(keys[keep & (lab == c)]))
        summary[f"parcels_{name}_all"] = len(np.unique(keys[train_mask & (lab == c)]))
        summary[f"pixels_{name}"] = int((keep & (lab == c)).sum())
    summary["tiles"] = len(np.unique(df["tile_id"].to_numpy()[keep]))
    return keep, summary


# =====================================================================================================================
# TILES: the image input of the tile models
# =====================================================================================================================
# The tile store (data_training_prep/03_plan_tiles.py, 04_cut_tiles.py) holds one GeoTIFF per 128 x 128 px tile
# (1.28 km): <tile_id>_img.tif with 12 months x 19 bands. Every labelled pixel of the pixel table knows its tile
# (tile_id) and its position in it (row, col), so the labels can be written into a 128 x 128 target map.
#
# This part turns the pixel table into training items for the network: one item = one tile image with a 128 x 128
# target map. A whole tile is needed because Prithvi works on 16 x 16 px patches and uses the surroundings of a
# pixel; the target map tells the loss which pixels are labelled. The items are handed to the training loop.
def tile_root():
    """Folder of the tile store of this region (tiles/<tile_id>_img.tif and tiles_info.json)."""
    return ROOT / "outputs" / REGION / "data_training_prep" / "03_tiles_128px" / "agyear"


def month_positions(n_months=12):
    """Day of the agricultural year at the middle of each month (for the L-TAE's time encoding).
    Output: 12 integers, [15, 45, 75, ..., 349] (30.44 = mean month length in days)."""
    return [int(15 + 30.44 * m) for m in range(n_months)]


def month_dates(season, start_month, n_months=12):
    """15th of each month of an agricultural year, e.g. '2023/24' with start 9 -> 2023-09-15 ... 2024-08-15.
    Prithvi receives these dates (year, day of year) as its temporal input."""
    y0 = int(season[:4])
    # (start_month - 1 + m) counts months from January of y0: // 12 gives the extra years, % 12 + 1 the month
    return [pd.Timestamp(y0 + (start_month - 1 + m) // 12, (start_month - 1 + m) % 12 + 1, 15) for m in range(n_months)]


class TileTable:
    """The labelled pixels grouped by tile: which rows of the pixel table lie in which tile.
    Input: the pixel table df and the first month of the agricultural year. Holds groups (tile_id -> row numbers of
    df) and meta (per tile: year, mean lat / lon of its labelled pixels, used as Prithvi's location input)."""

    def __init__(self, df, start_month):
        self.df = df
        self.groups = df.groupby("tile_id").indices                      # tile_id -> row numbers of df
        first = df.groupby("tile_id").agg(season=("season", "first"), lat=("lat", "mean"), lon=("lon", "mean"))
        self.meta = first                                                # year and centre (lat, lon) of each tile
        self.start_month = start_month                                   # 9 = the agricultural year starts in September

    def tiles_with(self, folds):
        """Tiles that hold at least one labelled pixel of the given folds (sorted list of tile_id). Tiles without
        such a pixel would give no loss and no prediction, so they are left out."""
        f = self.df["fold"].to_numpy()
        return sorted(t for t, idx in self.groups.items() if np.isin(f[idx], folds).any())


class TileDataset(torch.utils.data.Dataset):
    """One item = one tile: image x [12 months, 12 bands, 128, 128] (reflectance x 10,000, NaN = no clear
    observation), target [128, 128] (0 irrigated, 1 rainfed, -1 = no label / ignored) and the dates / location.
    Only the labelled pixels of `folds` enter the target: in training the training folds, in validation the
    validation fold, in testing the test fold. All other pixels of the tile are still in the image (context).
    A torch Dataset only needs __len__ (number of items) and __getitem__ (item i); the DataLoader (see loader) calls
    __getitem__ for many i in parallel and stacks the items into batches with collate.
    keep [N] bool (FRACTION < 1): pixels of dropped parcels get -1 in the target, so they give no loss, although
    they stay visible in the image."""

    def __init__(self, table, tiles, folds, augment=False, keep=None):
        self.dir = tile_root() / "tiles"
        info = json.loads((tile_root() / "tiles_info.json").read_text())
        mb = info["month_bands"]                                         # the 19 bands stored per month
        self.n_months, self.n_bands, self.nodata = info["n_months"], len(mb), info["nodata"]
        self.s2_idx = [mb.index(b) for b in S2_BANDS]                    # positions of the 12 S2 bands
        self.nclear_idx = mb.index("S2_NCLEAR")                          # number of clear scenes in the month
        self.table, self.tiles, self.folds, self.augment = table, list(tiles), list(folds), augment
        d = table.df
        self.rows, self.cols = d["row"].to_numpy(), d["col"].to_numpy()  # pixel position inside its tile
        self.labels, self.fold = d["label"].to_numpy(), d["fold"].to_numpy()
        self.keep = keep                                                 # FRACTION < 1: rows that keep their label

    def __len__(self):
        return len(self.tiles)

    def read(self, tile_id):
        """Read one tile GeoTIFF -> float32 [12 months, 12 S2 bands, 128, 128]; months without a clear observation
        are NaN, so the model can tell missing data from real values (it sets them to 0 after standardising)."""
        import rasterio
        with rasterio.open(self.dir / f"{tile_id}_img.tif") as src:
            a = src.read()                                               # [12 x 19, 128, 128]
        a = a.reshape(self.n_months, self.n_bands, *a.shape[1:])         # [12 months, 19 bands, 128, 128]
        s2 = a[:, self.s2_idx].astype(np.float32)                        # [12, 12, 128, 128]
        bad = (a[:, self.nclear_idx] <= 0) | (s2 == self.nodata).any(1)  # [12, 128, 128] no clear observation
        # bad[:, None] is [12, 1, 128, 128]; broadcast_to repeats it over the 12 bands -> [12, 12, 128, 128]
        s2[np.broadcast_to(bad[:, None], s2.shape)] = np.nan             # -> NaN in every band of that month
        return s2

    def __getitem__(self, i):
        """Item i: (x [12, 12, 128, 128] float32, target [128, 128] int64, meta dict, i). meta: latlon [2] (tile
        centre), year_doy [12, 2] (year and day of year of each month), week [12]."""
        tile_id = self.tiles[i]
        x = self.read(tile_id)
        target = np.full(x.shape[-2:], -1, dtype=np.int64)               # 128 x 128, all "ignore"
        idx = self.table.groups[tile_id]                                 # labelled pixels in this tile ...
        idx = idx[np.isin(self.fold[idx], self.folds)]                   # ... of the allowed folds only
        if self.keep is not None:
            idx = idx[self.keep[idx]]                                    # ... and of the kept parcels only
        target[self.rows[idx], self.cols[idx]] = self.labels[idx] - 1    # write their class: 0 irrigated, 1 rainfed
        # augmentation: the same field turned or mirrored is still the same class; showing random variants makes the
        # model rely less on orientation and acts as extra training data. Only for training, never for prediction.
        if self.augment:                                                 # training: random rotation / flip
            k = np.random.randint(4)                                     # 0, 90, 180 or 270 degrees
            x, target = np.rot90(x, k, axes=(2, 3)), np.rot90(target, k) # image and target turned together
            if np.random.rand() < 0.5:
                x, target = x[..., ::-1], target[..., ::-1]
        m = self.table.meta.loc[tile_id]
        dates = month_dates(m["season"], self.table.start_month, self.n_months)
        meta = {"latlon": np.array([m["lat"], m["lon"]], dtype=np.float32),             # tile centre
                "year_doy": np.array([[d.year, d.dayofyear] for d in dates], dtype=np.float32),   # date of each month
                "week": np.array([d.isocalendar().week for d in dates], dtype=np.float32)}
        # rot90 / [::-1] return views with unusual memory strides, which torch.from_numpy cannot take: copy them
        return np.ascontiguousarray(x), np.ascontiguousarray(target), meta, i


def collate(batch):
    """Stack the tiles of a batch: x [B, 12, 12, 128, 128], y [B, 128, 128], meta (dict of [B, ...]).
    Input: a list of B items from TileDataset.__getitem__. The item numbers are passed on as a plain list, so the
    prediction can find which tile each row of the batch is."""
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    y = torch.from_numpy(np.stack([b[1] for b in batch]))
    meta = {k: torch.from_numpy(np.stack([b[2][k] for b in batch])) for k in batch[0][2]}
    return x, y, meta, [b[3] for b in batch]


LOADER_TIMEOUT = 600   # s; a batch that takes longer means a loader worker died: fail the job instead of hanging
LOADER_RETRIES = 3     # times an epoch (or a prediction pass) is redone after a crashed loader worker


def loader_failed(e):
    """True for errors of the DataLoader workers, not of the model: a worker that died, timed out or lost its
    shared-memory file (seen on the cluster when another job starts or ends on the same node)."""
    msg = str(e)
    return any(k in msg for k in ("DataLoader worker", "DataLoader timed out", "shared memory", "torch_shm"))


def loader(ds, batch, shuffle):
    """Reads tiles in WORKERS parallel processes while the GPU trains.
    Returns a DataLoader that yields (x, y, meta, ids) batches of `batch` tiles. shuffle = True (training): new random
    order every epoch, and an incomplete last batch is dropped (drop_last). pin_memory speeds up the copy to the
    GPU; persistent_workers keeps the reading processes alive between epochs."""
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=WORKERS, collate_fn=collate,
                                       drop_last=shuffle and len(ds) > batch, pin_memory=DEVICE == "cuda",
                                       persistent_workers=WORKERS > 0, timeout=LOADER_TIMEOUT if WORKERS > 0 else 0)


# =====================================================================================================================
# BUILDING BLOCKS: L-TAE and the convolution unit
# =====================================================================================================================
# Small network parts of the head. Prithvi gives one feature vector per patch and month; the L-TAE merges the 12
# months of a patch into one vector (the crop calendar is what separates irrigated from rainfed), and conv_gn is
# the convolution unit of the decoder. They are used by PrithviSegmenter below.
class LTAE(nn.Module):
    """Lightweight temporal attention encoder (Garnot & Landrieu 2020): turns a series of 12 monthly vectors into
    one vector. x [B, T, d_in], mask [B, T] (True = month observed) -> features [B, d_out], attention [B, heads, T].
    How: every month vector gets a code of its date added; each of the 16 heads has one learned query ("which months
    matter?") and scores every month against it; softmax turns the scores into weights that sum to 1; the output is
    the weighted sum of the months. Here B is the number of patches (tiles x 8 x 8), d_in = 1024, d_out = 256.
    nn.Module is the PyTorch base class of every network part: __init__ creates the weights, forward computes."""

    def __init__(self, d_in, positions, n_head=16, d_k=8, d_model=256, mlp=(256, 128), dropout=0.2, T=1000):
        super().__init__()
        self.n_head, self.d_k = n_head, d_k
        self.inconv = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model))   # d_in -> d_model per month
        pos = torch.tensor(positions, dtype=torch.float32)[:, None]      # day of the year of each month
        # sinusoidal date code (as in the original transformer): sines / cosines of the day at many wavelengths,
        # so nearby dates get similar codes; 16 values per head, repeated for the 16 heads
        div = torch.pow(T, 2 * (torch.arange(d_model // n_head) // 2) / (d_model // n_head))
        table = pos / div
        table[:, 0::2], table[:, 1::2] = torch.sin(table[:, 0::2]), torch.cos(table[:, 1::2])
        # register_buffer: stored with the model and moved to the GPU with it, but not a trainable weight
        self.register_buffer("pe", table.repeat(1, n_head))              # [T, d_model] sinusoidal "when" code
        self.query = nn.Parameter(torch.randn(n_head, d_k) * d_k ** -0.5)   # one learned question per head
        self.fc_k = nn.Linear(d_model, n_head * d_k)                     # keys: what each month offers
        layers, d = [], d_model                                          # MLP after the attention: 256 -> mlp sizes
        for h in mlp:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)                               # training only: zero a random share of values
        self.d_out = d

    def forward(self, x, mask=None):
        """x [b, t, d_in], mask [b, t] -> (features [b, d_out], attention weights [b, n_head, t])."""
        b, t, _ = x.shape
        h = self.inconv(x) + self.pe[:t]                                 # month vector + its date code
        k = self.fc_k(h).view(b, t, self.n_head, self.d_k)               # [b, t, 16 heads, 8]
        # einsum: dot product of each month's key with the head's query -> s [b, 16 heads, t]
        s = torch.einsum("bthd,hd->bht", k, self.query) / math.sqrt(self.d_k)   # score of each month per head
        if mask is not None:
            s = s.masked_fill(~mask[:, None, :], -1e4)                   # months without data get ~0 weight
        att = torch.softmax(s.float(), dim=-1).to(h.dtype)               # weights over the 12 months (sum 1)
        v = h.view(b, t, self.n_head, -1)                                # each head reads its own channel group
        # [b, 16, t] weights x [b, t, 16, 16] values -> [b, 16 heads, 16] -> reshape to [b, 256]
        z = torch.einsum("bht,bthc->bhc", att, v).reshape(b, -1)         # weighted sum of the months
        return self.dropout(self.mlp(z)), att


def conv_gn(cin, cout, k=3):
    """Convolution + group normalisation + ReLU (the unit of the decoders).
    [B, cin, H, W] -> [B, cout, H, W]: a k x k convolution mixes each cell with its neighbours (padding keeps the
    size), GroupNorm rescales groups of channels to mean 0 / std 1 (works with small batches, unlike BatchNorm),
    ReLU sets negative values to 0 (the non-linearity)."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.GroupNorm(min(16, cout // 4), cout),
                         nn.ReLU(inplace=True))

# =====================================================================================================================
# DECODER: feature pyramid and UPerNet head
# =====================================================================================================================
# Turns the coarse 8 x 8 map of month-merged patch features (one cell = 16 x 16 px = 160 m) back into a finer class
# map. The pyramid makes 4 versions of the map at different cell sizes; UPerNet combines coarse context (what the
# surroundings look like) with finer detail and outputs 2 class scores per cell on a 32 x 32 grid (40 m cells).
class UPerHead(nn.Module):
    """UPerNet head (Xiao et al. 2018): pyramid pooling on the coarsest level, FPN top-down path, fusion of all
    levels, 1 x 1 classifier. feats: list of maps from fine to coarse. Pool sizes 1, 2, 4 (instead of 1, 2, 3, 6):
    the coarsest map of a 128 px tile has only 4 x 4 or 8 x 8 cells.
    Here: feats = [B, 128, 32, 32], [B, 128, 16, 16], [B, 128, 8, 8], [B, 128, 4, 4] -> scores [B, 2, 32, 32].
    Pyramid pooling: the coarsest map is averaged to 1 x 1, 2 x 2 and 4 x 4 cells (tile-wide context). FPN (feature
    pyramid network) top-down path: each coarser map is upsampled and added to the next finer one."""

    def __init__(self, in_chs, ch=128, n_classes=N_CLASSES, pool_scales=(1, 2, 4)):
        super().__init__()
        self.lateral = nn.ModuleList([conv_gn(c, ch, 1) for c in in_chs[:-1]])       # each level -> 128 channels
        self.ppm = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s), conv_gn(in_chs[-1], ch, 1)) for s in pool_scales])
        self.bottleneck = conv_gn(in_chs[-1] + len(pool_scales) * ch, ch)
        self.fpn = nn.ModuleList([conv_gn(ch, ch) for _ in in_chs[:-1]])
        self.fuse = conv_gn(len(in_chs) * ch, ch)
        self.cls = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(ch, n_classes, 1))    # 128 -> 2 class scores

    def forward(self, feats):
        """feats: 4 maps, fine to coarse, 128 channels each -> class scores [B, 2, size of the finest map]."""
        top = feats[-1]                                                  # coarsest map
        pooled = [F.interpolate(p(top), size=top.shape[-2:], mode="bilinear", align_corners=False) for p in self.ppm]
        lat = [l(f) for l, f in zip(self.lateral, feats[:-1])] + [self.bottleneck(torch.cat([top] + pooled, 1))]
        for i in range(len(lat) - 1, 0, -1):                             # top-down: coarse context added to finer maps
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        outs = [f(l) for f, l in zip(self.fpn, lat[:-1])] + [lat[-1]]
        size = outs[0].shape[-2:]                                        # size of the finest map (32 x 32)
        outs = [o if o.shape[-2:] == size else F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs]
        # cat: 4 x 128 = 512 channels at 32 x 32 -> fuse: 128 channels -> cls: 2 class scores per cell
        return self.cls(self.fuse(torch.cat(outs, 1)))                   # all levels stacked, mixed, classified


class ViTPyramid(nn.Module):
    """Single-scale patch features -> 4 scales (x4, x2, x1, x0.5), as for plain ViTs in PANGAEA / ViTDet.
    For 16 px patches: 8 x 8 -> 32 x 32 (40 m), 16 x 16, 8 x 8, 4 x 4 cells.
    Here: [B, 256, 8, 8] -> [B, 128, 32, 32], [B, 128, 16, 16], [B, 128, 8, 8], [B, 128, 4, 4]. A ViT gives only one
    scale; UPerNet expects several, so they are made by learned upsampling and by pooling."""

    def __init__(self, cin, ch):
        super().__init__()
        # ConvTranspose2d(kernel 2, stride 2): learned upsampling that doubles height and width; twice = x4
        self.up4 = nn.Sequential(nn.ConvTranspose2d(cin, ch, 2, 2), nn.GroupNorm(16, ch), nn.GELU(), nn.ConvTranspose2d(ch, ch, 2, 2))
        self.up2 = nn.ConvTranspose2d(cin, ch, 2, 2)
        self.same = nn.Conv2d(cin, ch, 1)
        self.down = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(cin, ch, 1))   # max of each 2 x 2 cells: half size

    def forward(self, x):
        """x [B, cin, n, n] -> list of 4 maps [B, ch, 4n, 4n], [B, ch, 2n, 2n], [B, ch, n, n], [B, ch, n/2, n/2]."""
        return [self.up4(x), self.up2(x), self.same(x), self.down(x)]


class PixelPyramid(nn.Module):
    """10 m pixel features -> 4 scales (x1, x1/2, x1/4, x1/8) by average pooling, for the UPerNet head.
    Not used in this experiment: the Prithvi model below uses ViTPyramid."""

    def forward(self, x):
        """x [B, C, H, W] -> [x, [B, C, H/2, W/2], [B, C, H/4, W/4], [B, C, H/8, W/8]]."""
        return [x] + [F.avg_pool2d(x, k) for k in (2, 4, 8)]

# =====================================================================================================================
# ENCODER: Prithvi-EO-2.0 and LoRA adapters
# =====================================================================================================================
# Loads the pretrained Prithvi encoder (or the same architecture with random weights for "scratch") and defines
# LoRA, the parameter-efficient way of adapting it. PrithviSegmenter below takes a fresh copy of the encoder for every
# model and, depending on STRATEGY, locks it, adds LoRA adapters to it, or trains all of it.
class Prithvi:
    """Prithvi-EO-2.0-300M-TL (Szwarcman et al. 2024); model card bands HLS B02-B07 = Sentinel-2 B2 B3 B4 B8A B11 B12.
    MEAN / STD: the pretraining statistics (reflectance x 10,000).
    The input must be standardised with these statistics, ((value - MEAN) / STD), because the encoder learned its
    weights on inputs scaled this way. A 128 px tile gives 128 / 16 = 8 x 8 patches = 64 tokens per month.
    "TL" = the variant with temporal and location inputs (dates of the months, tile centre)."""
    S2_NAMES = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], dtype=np.float32)
    STD = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], dtype=np.float32)
    PATCH_PX, DIM, FRAMES_PER_PASS, USE_COORDS = 16, 1024, 4, True   # 16 px patches, 1,024-d tokens, 4 months per pass
    WEIGHTS_DIR = ROOT / "checkpoints" / "prithvi"

    @classmethod
    def load_encoder(cls, pretrained=True):
        """pretrained = False: the same architecture with random initial weights (training from scratch).
        Builds the encoder through the terratorch model registry (downloads the weights on first use) and returns it
        in eval mode. num_frames = 4: the encoder is built for clips of 4 months."""
        cls.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(cls.WEIGHTS_DIR)               # weights kept in checkpoints/prithvi/
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(cls.WEIGHTS_DIR)
        from terratorch.registry import BACKBONE_REGISTRY
        return BACKBONE_REGISTRY.build("prithvi_eo_v2_300_tl", pretrained=pretrained,
                                       num_frames=cls.FRAMES_PER_PASS).eval()


_ENCODER = {}                                                    # pretrained encoder loaded once per process


def new_encoder(pretrained=True):
    """A copy of the pretrained encoder (every model gets its own copy, so LoRA adapters or fine-tuned weights of one
    round never reach the next), or a new random initialisation, drawn from the seed set before the model is built.
    Loading from disk once and deep-copying in memory is faster than reading the 300 M weights for every model."""
    if not pretrained:
        return Prithvi.load_encoder(pretrained=False).cpu()
    if "prithvi" not in _ENCODER:
        _ENCODER["prithvi"] = Prithvi.load_encoder().cpu()
    return copy.deepcopy(_ENCODER["prithvi"])


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) B A x with W frozen, A random (Kaiming), B zero (Hu et al. 2021). B = 0 at the start, so
    the adapted layer begins exactly as the pretrained one; only A and B (r x in + out x r numbers) are trained.
    Idea: fine-tuning changes W by some update dW; LoRA assumes this update can be written as the product B A of two
    thin matrices (rank r = 16), which needs far fewer numbers. Example, qkv layer of one Prithvi block (1024 -> 3072):
    W has 3,145,728 numbers; A [16 x 1024] + B [3072 x 16] have 65,536 (2%). Over qkv, fc1 and fc2 of 24 blocks
    this gives about 5.5 M adapter weights against about 300 M encoder weights.
    Input x [..., in_features] -> output [..., out_features], the same shapes as the replaced layer."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base                                                 # the pretrained layer (frozen)
        # nn.Parameter = a tensor that the optimiser updates (requires_grad is True by default)
        self.a = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))                 # the default initialisation of nn.Linear
        self.scale = alpha / r                                           # 32 / 16 = 2

    # weight / bias pass through to the pretrained layer, so the replaced layer still offers .weight and .bias
    # like an nn.Linear, in case other code reads them
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        # W x (+ bias) of the frozen layer, plus the low-rank correction: x -> A (down to 16 values) -> B (back up)
        return self.base(x) + (x @ self.a.t() @ self.b.t()) * self.scale


def add_lora(module, r, alpha, targets):
    """Replace every nn.Linear whose name is in targets by a LoRALinear; returns the number replaced.
    With targets (qkv, fc1, fc2) and 24 Prithvi blocks: 72 layers. qkv computes the queries, keys and values of the
    self-attention; fc1 and fc2 are the two layers of the MLP that follows it in each block."""
    n = 0
    # list(...) first: the loop changes the model, so walk over a fixed list of the original modules
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, r, alpha))       # the old layer now lives inside as .base
                n += 1
    if n == 0:
        raise SystemExit(f"LoRA: no layer named {targets} found in the encoder")
    return n


# =====================================================================================================================
# MODEL: Prithvi + temporal head + decoder
# =====================================================================================================================
# The full network of every E05 run. The four strategies build the same layers and differ only in which encoder
# weights have requires_grad = True (= receive gradients and are updated) and in their initial values. The head
# (L-TAE, pyramid, UPerNet) is new and trained in every strategy. The model is handed to train_tile_model.
class PrithviSegmenter(nn.Module):
    """Prithvi encoder + L-TAE over the months + pyramid + UPerNet -> class scores [B, 2, H, W].
    Encoder modes: frozen = True (pretrained, locked); lora_rank > 0 (pretrained, locked, low-rank adapters
    trained); frozen = False (every encoder weight trained: fine-tuning with pretrained = True, training from
    scratch with pretrained = False).
    Input: x [B, 12 months, 12 S2 bands, 128, 128] (reflectance x 10,000, NaN = no clear observation) and meta (dates,
    tile centre). Output: class scores (logits, before softmax) [B, 2, 128, 128]."""

    def __init__(self, frozen=True, lora_rank=0, lora_alpha=16, pretrained=True, lora_targets=None, ltae_dim=256,
                 decoder_ch=128):
        super().__init__()
        if not pretrained and (frozen or lora_rank):
            raise SystemExit("pretrained = False needs frozen = False and no LoRA (a frozen random encoder is useless)")
        self.encoder = new_encoder(pretrained)
        self.mod = Prithvi
        full = not frozen and not lora_rank                 # every encoder weight trained
        # requires_grad = False: PyTorch computes no gradient for the weight and the optimiser never changes it
        # (frozen, lora: all ~300 M pretrained weights locked; finetune, scratch: all trainable)
        for p in self.encoder.parameters():
            p.requires_grad = full
        self.adapted = 0
        if lora_rank:                                       # adapters are new weights: they learn
            self.adapted = add_lora(self.encoder, lora_rank, lora_alpha, lora_targets)
        # self.frozen is True only for "frozen": with LoRA the gradients must still flow through the encoder to
        # reach the adapters, so LoRA counts as "not frozen" in forward() and train()
        self.frozen = frozen and not lora_rank
        self.bands = [S2_BANDS.index(b) for b in Prithvi.S2_NAMES]       # B2 B3 B4 B8A B11 B12
        # mean / std shaped [1, 1, 6, 1, 1] so they broadcast over [B, T, 6 bands, H, W]
        self.register_buffer("mean", torch.tensor(Prithvi.MEAN, dtype=torch.float32).view(1, 1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(Prithvi.STD, dtype=torch.float32).view(1, 1, -1, 1, 1))
        self.patch = Prithvi.PATCH_PX
        self.ltae = LTAE(Prithvi.DIM, month_positions(), n_head=16, d_k=8, d_model=256, mlp=(ltae_dim,), dropout=0.1)
        self.pyramid = ViTPyramid(ltae_dim, decoder_ch)                  # [B, 256, 8, 8] -> 4 maps of 128 channels
        self.head = UPerHead([decoder_ch] * 4, decoder_ch)               # 4 maps -> [B, 2, 32, 32]

    def train(self, mode=True):
        """model.train() switches dropout on (training mode); model.eval() = train(False) switches it off for
        prediction. A frozen encoder is kept in eval mode even during training, so it computes exactly the same
        features as the pretrained model (as in E04)."""
        super().train(mode)
        if self.frozen:
            self.encoder.eval()                       # frozen encoder: no dropout / norm statistics updates
        return self

    def encode_months(self, x, meta):
        """x [B, T, C, H, W] normalised -> patch features [B, T, 1024, 8, 8]. Prithvi takes 4 months per pass, so
        the 12 months go in as 3 passes (S O N D | J F M A | M J J A), each with its dates and the tile centre.
        Within a pass the 4 months can attend to each other; between passes there is no exchange inside Prithvi
        (the L-TAE combines all 12 months afterwards)."""
        b, t, c, h, w = x.shape                                          # [B, 12, 6, 128, 128]
        n = h // self.patch                                              # 128 / 16 = 8 patches per side
        frames = Prithvi.FRAMES_PER_PASS
        out = []
        for f0 in range(0, t, frames):
            clip = x[:, f0:f0 + frames].transpose(1, 2)                 # [B, C, T', H, W] = [B, 6, 4, 128, 128]
            kw = {"temporal_coords": meta["year_doy"][:, f0:f0 + frames].to(x.device),
                  "location_coords": meta["latlon"].to(x.device)}
            # forward_features returns the output of every block; [-1] = last block, [B, 1 + 4 x 64, 1024];
            # token 0 is a summary (class) token, not a patch, so it is dropped -> [B, 256 tokens, 1024]
            tok = self.encoder.forward_features(clip, **kw)[-1][:, 1:, :]   # last block, class token dropped
            out.append(tok.reshape(b, clip.shape[2], n, n, -1))          # [B, 4 months, 8, 8, 1024]
        # cat over the 3 passes -> [B, 12, 8, 8, 1024]; permute -> [B, 12, 1024, 8, 8] (channels before rows / cols)
        return torch.cat(out, 1).permute(0, 1, 4, 2, 3)

    def forward(self, x, meta):
        """x [B, 12, 12, 128, 128], meta -> class scores [B, 2, 128, 128]. Shapes of each step are noted below."""
        valid = ~torch.isnan(x).any(2)                                      # [B, T, H, W] observed pixel / month
        # missing -> 0 after standardising: 0 is the pretraining mean of the band, a neutral value for the encoder
        # (the mask above still tells the L-TAE which months were really observed)
        x = torch.nan_to_num((x[:, :, self.bands] - self.mean) / self.std, nan=0.0)   # 6 bands, standardised
        # frozen: no gradients through the encoder, which saves memory and time (nothing there to update);
        # lora / finetune / scratch: gradients flow through the encoder to the trainable weights
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):   # frozen: no encoder gradients
            f = self.encode_months(x, meta)                                 # [B, T, D, n, n]
        b, t, d, n, _ = f.shape
        # max over each 16 x 16 px patch: a month counts as observed if at least one pixel of the patch is clear
        pv = F.adaptive_max_pool2d(valid.float(), n) > 0                    # [B, T, n, n] month observed in patch
        # [B, 12, 1024, 8, 8] -> permute [B, 8, 8, 12, 1024] -> reshape [B x 64, 12, 1024]: every patch becomes
        # one sample with a 12-month series, so the L-TAE treats all patches of all tiles at once
        seq = f.float().permute(0, 3, 4, 1, 2).reshape(b * n * n, t, d)     # one 12-month series per patch
        mask = pv.permute(0, 2, 3, 1).reshape(b * n * n, t)              # [B x 64, 12], same order as seq
        mask = mask | ~mask.any(1, keepdim=True)                         # a patch never observed: use all months
        z, _ = self.ltae(seq, mask)                                      # [b * n * n, 256]
        z = z.reshape(b, n, n, -1).permute(0, 3, 1, 2)                  # back to a map [B, 256, 8, 8]
        logits = self.head(self.pyramid(z))                              # [B, 2, 32, 32]
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)   # -> 128 x 128


# =====================================================================================================================
# TRAINING AND PREDICTION
# =====================================================================================================================
# The training loop (train_tile_model), the prediction of the labelled pixels of a set of tiles (predict_tiles) and
# the cross-validation driver (run_tile_experiment) that runs 5 rounds x 3 seeds, fills the out-of-fold
# probabilities [N pixels, 2] and hands them to save_run. Identical for the four strategies, except for which weights
# the optimiser updates and at which learning rate.
def class_weights(y):
    """Loss weight per class, inversely proportional to its pixel count, mean 1: N / (2 * N_class).
    With 89% irrigated pixels: irrigated ~0.56, rainfed ~4.4, so a wrong rainfed pixel costs ~8x more.
    Why: without weights the model can reach a low loss by calling almost everything irrigated; the weights make
    both classes count equally in the loss, which matches the macro-F1 used for model selection.
    Input: labels y [n] (1 / 2) of the training pixels of the round. Output: [2] weights (irrigated, rainfed)."""
    counts = np.array([(y == c).sum() for c in CLASSES], dtype=float)
    return np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0.0)


def cpu_copy(obj):
    """Deep copy of a (nested) state dict with every tensor on the CPU.
    A state dict holds the current values of the weights (model) or of the optimiser's running averages; a copy on
    the CPU keeps a snapshot without using GPU memory."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_copy(v) for v in obj)
    return obj


# @torch.no_grad(): no gradients are recorded inside this function (prediction only), which saves memory and time
@torch.no_grad()
def predict_tiles(model, ds, pixel_folds):
    """Run the model over every tile of ds and read the class probabilities at the labelled pixels of
    `pixel_folds`. Returns (row numbers of df, probabilities [n, 2]).
    Used after every epoch on the validation fold (early stopping) and once per seed on the test fold. The whole
    pass is repeated if a data-loading process crashes (LOADER_RETRIES)."""
    model.eval()                                                         # no dropout
    table = ds.table
    for attempt in range(LOADER_RETRIES + 1):
        rows, probs = [], []
        try:
            for x, _, meta, ids in loader(ds, BATCH, False):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    # softmax over the class axis turns the 2 scores of each pixel into probabilities that sum to 1
                    p = torch.softmax(model(x.to(DEVICE), meta).float(), 1).cpu().numpy()   # [B, 2, 128, 128]
                for j, i in enumerate(ids):                              # for each tile of the batch
                    idx = table.groups[ds.tiles[i]]                      # its labelled pixels
                    idx = idx[np.isin(ds.fold[idx], pixel_folds)]        # of the folds asked for
                    rows.append(idx)
                    # p[j] [2, 128, 128] indexed at the pixel positions -> [2, n]; .T -> [n, 2]
                    probs.append(p[j][:, ds.rows[idx], ds.cols[idx]].T)  # probabilities at their (row, col)
            return np.concatenate(rows), np.concatenate(probs)
        except RuntimeError as e:             # the prediction has no state: simply run it again
            if attempt == LOADER_RETRIES or not loader_failed(e):
                raise
            print(f"    WARNING prediction: data loader failed ({str(e).splitlines()[0][:150]}); "
                  f"retry {attempt + 1}/{LOADER_RETRIES}", flush=True)


def train_tile_model(model, train_ds, val_ds, val_fold, weights, seed, log):
    """Masked, class-weighted cross-entropy: the loss is computed only at the labelled training pixels of each
    tile (target -1 elsewhere). Early stopping on the validation pixels' macro-F1; the best epoch is kept.
    Logged per epoch: training loss, validation loss (the same weighted cross-entropy), validation macro-F1 and
    rainfed F1. Trainable encoder weights (LoRA or full) get ENCODER_LR and are kept in the best state.
    Inputs: model, training / validation TileDatasets, validation fold number, class weights [2], seed, logger.
    Outputs: the model with the weights of its best epoch, and the history (one dict per epoch).
    Early stopping: the training loss keeps falling, but after some epochs the model starts to memorise the training
    parcels and the validation score drops (overfitting); keeping the best validation epoch avoids that."""
    torch.manual_seed(seed)
    np.random.seed(seed)                                                 # flips / rotations of the training tiles
    model = model.to(DEVICE)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]   # only the weights that learn
    # split the trainable weights: encoder (frozen: none; lora: the A / B adapters; finetune, scratch: all) and head
    enc = [p for n, p in named if n.startswith("encoder.")]
    head = [p for n, p in named if not n.startswith("encoder.")]
    log.info(f"    trainable parameters: {sum(p.numel() for _, p in named) / 1e6:.2f} M "
             f"(encoder {sum(p.numel() for p in enc) / 1e6:.2f} M, head {sum(p.numel() for p in head) / 1e6:.2f} M)")
    # parameter groups: the optimiser can use a different learning rate per group (head 1e-4, encoder ENCODER_LR)
    groups = [{"params": head, "lr": LR}]
    if enc:                                                              # LoRA adapters or the whole encoder
        groups.append({"params": enc, "lr": ENCODER_LR or LR})
    # AdamW: gradient descent with a per-weight step size adapted from recent gradients, plus weight decay
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = max(1, len(train_ds) // BATCH)
    sched = None
    if WARMUP_EPOCHS:                                                    # linear warm-up over the first epoch(s), then constant
        warm = WARMUP_EPOCHS * steps_per_epoch
        # LambdaLR multiplies every group's learning rate by the factor: 1/warm at the first step, rising linearly
        # to 1 after `warm` steps (one epoch), then 1. Example: 500 steps per epoch -> step 50 uses 10% of LR
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warm))
    params = [p for _, p in named]                                       # for gradient clipping
    trainable = {n for n, _ in named}                                    # names of the weights to snapshot / keep
    w = np.asarray(weights, dtype=np.float64)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE),
                                  ignore_index=-1)                       # -1 = unlabelled pixel: no loss
    y_all = train_ds.labels
    best, best_state, wait, history = -1.0, None, 0, []

    def train_epoch():
        """One pass over all training tiles in random order; returns the loss of every batch."""
        model.train()                                                    # training mode: dropout on
        losses = []
        for x, y, meta, _ in loader(train_ds, BATCH, True):              # batches of BATCH tiles, shuffled
            if (y >= 0).sum() == 0:
                continue                                                 # no labelled pixel in the batch
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):   # bfloat16 on the GPU (memory, speed)
                logits = model(x.to(DEVICE), meta)                       # [B, 2, 128, 128] class scores per pixel
            loss = loss_fn(logits.float(), y.to(DEVICE))                 # only at the labelled pixels
            # the three steps of one update: clear the old gradients, compute new ones from this loss
            # (backpropagation), then let the optimiser change the weights
            opt.zero_grad()
            loss.backward()                                              # gradients flow back to the trained parts
            if GRAD_CLIP:
                # if the norm of all gradients together exceeds 1, all are scaled down by the same factor
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)        # limit the size of one update
            opt.step()
            if sched is not None:
                sched.step()                                             # next warm-up factor
            losses.append(loss.item())                                   # .item(): the loss as a Python number
        return losses

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        # state at the start of the epoch, so an epoch broken by a crashed loader worker is redone from the same point
        # (only the head and the trainable encoder weights: locked encoder weights never change)
        snap = (cpu_copy({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.") or k in trainable}),
                cpu_copy(opt.state_dict()), cpu_copy(sched.state_dict()) if sched is not None else None,
                torch.get_rng_state())
        for attempt in range(LOADER_RETRIES + 1):
            try:
                losses = train_epoch()
                break
            except RuntimeError as e:
                if attempt == LOADER_RETRIES or not loader_failed(e):
                    raise
                log.warning(f"    epoch {epoch}: data loader failed ({str(e).splitlines()[0][:150]}); "
                            f"epoch redone from its start, retry {attempt + 1}/{LOADER_RETRIES}")
                model.load_state_dict(snap[0], strict=False)
                opt.load_state_dict(snap[1])
                if sched is not None:
                    sched.load_state_dict(snap[2])
                torch.set_rng_state(snap[3])
        t_train = time.time() - t0
        rows, p = predict_tiles(model, val_ds, [val_fold])               # validation pixels after this epoch
        yv = y_all[rows] - 1                                             # true class 0 / 1 of the validation pixels
        pred = p.argmax(1)                                               # predicted class = the larger probability
        cm = np.zeros((N_CLASSES, N_CLASSES))
        np.add.at(cm, (yv, pred), 1)                                     # +1 in cell (true, predicted) per pixel
        m = metrics_from_confusion(cm)
        f1, rain_f1 = m["macro_f1"], m["f1_rainfed"]
        # p[np.arange(n), yv] picks each pixel's probability of its true class; -log of it is the cross-entropy
        nll = -np.log(np.clip(p[np.arange(len(yv)), yv], 1e-7, 1.0))      # same weighted loss as in training
        val_loss = float((w[yv] * nll).sum() / w[yv].sum())
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_macro_f1": float(f1), "val_f1_rainfed": float(rain_f1),
                        "seconds": round(time.time() - t0), "seconds_train": round(t_train)})
        if f1 > best:                                                    # better than every earlier epoch: keep it
            best, wait = f1, 0
            # copy of the head and trainable encoder weights only: for frozen / lora the ~300 M locked weights are the
            # same in every epoch, so copying them would only cost memory
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                          if not k.startswith("encoder.") or k in trainable}
        else:
            wait += 1
        log.info(f"    epoch {epoch:3d} loss {np.mean(losses):.4f} val loss {val_loss:.4f} val macro-F1 {f1:.4f} "
                 f"rainfed F1 {rain_f1:.4f} ({time.time() - t0:.0f}s){' *' if wait == 0 else ''}")
        if wait >= PATIENCE:                                             # no improvement for PATIENCE epochs: stop
            break
    # strict=False: best_state holds only part of the weights; the others (locked encoder) stay as they are
    model.load_state_dict(best_state, strict=False)                      # back to the best epoch
    return model, history


def run_tile_experiment(run_name, build_model, settings):
    """5-fold spatial cross-validation with a tile model. For each of the 5 rounds and each seed: build a new model, train it on
    the tiles of the training folds, stop on the validation fold, predict the tiles of the test fold. The test
    probabilities of the seeds are averaged; after 5 rounds every labelled pixel has an out-of-fold prediction.
    Inputs: run_name (e.g. "lora_p025"), build_model (function that returns a new model), settings (dict written to
    run_config.json). Output: nothing returned; save_run writes the results folder.
    With FRACTION < 1 only the training labels are thinned (label_subset); validation and test tiles are complete."""
    out_dir = results_dir(run_name)
    log = get_logger(out_dir)
    df, X, info = load_samples(REGION)                                   # the same labelled pixels as E01 / E02
    if QUICK_TEST:                                                       # quick test: a few tiles per fold
        rng = np.random.default_rng(SEED)
        keep = []
        for f in range(5):
            t = df.loc[df["fold"] == f, "tile_id"].unique()
            keep += list(rng.choice(t, min(QUICK_TILES // 5, len(t)), replace=False))
        sel = df["tile_id"].isin(keep).to_numpy()
        df, X = df[sel].reset_index(drop=True), X[sel]
    table = TileTable(df, info["start_month"])
    y, folds = df["label"].to_numpy(), df["fold"].to_numpy()
    log.info(f"{settings['experiment']} {REGION} {run_name}: {len(df):,} pixels in {len(table.groups):,} tiles, device {DEVICE}")
    proba = np.zeros((len(df), N_CLASSES), dtype=np.float32)             # filled fold by fold (out-of-fold)
    history, subsets = [], []
    for k, train_f, val_f, test_f in rounds():                           # 5 rounds
        if FRACTION < 1:                                                 # only a share of the training parcels
            keep, summ = label_subset(df, np.isin(folds, train_f), FRACTION, SUBSET_SEED)
            subsets.append(dict(summ, round=k + 1))
            tr_rows = np.flatnonzero(keep)                               # row numbers of the kept training pixels
            # only tiles with at least one kept pixel are trained on: fewer parcels also means fewer tiles
            train_tiles = sorted(df["tile_id"].iloc[tr_rows].unique())
            train_ds = TileDataset(table, train_tiles, train_f, augment=True, keep=keep)
            log.info(f"  round {k + 1}: {FRACTION:.0%} of the training parcels: irrigated "
                     f"{summ['parcels_irrigated']:,}/{summ['parcels_irrigated_all']:,}, rainfed "
                     f"{summ['parcels_rainfed']:,}/{summ['parcels_rainfed_all']:,}")
        else:
            tr_rows = np.flatnonzero(np.isin(folds, train_f))            # labelled training pixels
            train_ds = TileDataset(table, table.tiles_with(train_f), train_f, augment=True)   # their tiles, augmented
        val_ds = TileDataset(table, table.tiles_with([val_f]), [val_f])
        test_ds = TileDataset(table, table.tiles_with([test_f]), [test_f])
        w = class_weights(y[tr_rows])                                    # from the training pixels of this round
        log.info(f"  round {k + 1}: tiles train {len(train_ds):,} | val {len(val_ds):,} | test {len(test_ds):,}")
        acc = np.zeros((len(df), N_CLASSES), dtype=np.float32)          # sum of the test probabilities of the seeds
        for s in range(N_SEEDS):                                         # 3 trainings with different initial weights
            sd = SEED + 1000 * s
            torch.manual_seed(sd)                                        # initial weights of the trained parts
            model = build_model(tr_rows, df, X, info)                    # a new model (encoder copy + new head)
            model, hist = train_tile_model(model, train_ds, val_ds, val_f, w, sd, log)
            history += [dict(h, round=k + 1, seed=sd) for h in hist]
            rows, p = predict_tiles(model, test_ds, [test_f])            # test pixels of this round
            acc[rows] += p
            del model                                                    # free the GPU memory before the next model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        te = np.flatnonzero(folds == test_f)
        proba[te] = acc[te] / N_SEEDS                                    # mean over the seeds
    settings = dict(settings, region=REGION, lr=LR, weight_decay=WEIGHT_DECAY, batch=BATCH, epochs=EPOCHS,
                    patience=PATIENCE, n_seeds=N_SEEDS, tiles=len(table.groups), label_fraction=FRACTION,
                    subset_seed=SUBSET_SEED, encoder_lr=ENCODER_LR, warmup_epochs=WARMUP_EPOCHS, grad_clip=GRAD_CLIP)
    tables = {"training_history.csv": pd.DataFrame(history)}
    if subsets:
        tables["label_subset.csv"] = pd.DataFrame(subsets)
    save_run(out_dir, df, proba, settings, log, tables)

# =====================================================================================================================
# METRICS WITH BLOCK-BOOTSTRAP CONFIDENCE INTERVALS
# =====================================================================================================================
# Scores the out-of-fold predictions. Macro-F1 (mean of the F1 of irrigated and rainfed) is the headline metric,
# because overall accuracy would look high even if the rare rainfed class were missed. The 95% confidence intervals
# come from a block bootstrap: whole 20 km blocks are resampled, because neighbouring pixels are not independent.
# The same draws (BOOT_SEED) are used in every experiment, so report.py can compare runs pair by pair.
def metrics_from_confusion(cm_pix):
    """cm_pix: 2 x 2 pixel confusion (rows = true class, columns = predicted class). Returns macro-F1 (headline),
    overall accuracy and F1 / precision / recall per class.
    Precision = of the pixels predicted as a class, the share that truly is that class; recall = of the pixels of a
    class, the share found; F1 = 2 TP / (2 TP + FP + FN), the harmonic mean of the two."""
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
    Input: oof table (label, pred, block_id per pixel) and the list of blocks. Computed once, so each bootstrap draw
    only has to add up block matrices instead of recounting pixels."""
    pos = {b: i for i, b in enumerate(blocks)}                          # block id -> index 0 .. n_blocks - 1
    cm_pix = np.zeros((len(blocks), N_CLASSES, N_CLASSES))
    bi = oof["block_id"].map(pos).to_numpy()
    np.add.at(cm_pix, (bi, oof["label"].to_numpy() - 1, oof["pred"].to_numpy() - 1), 1)   # count every pixel
    return cm_pix


def score(oof, n_boot=N_BOOT):
    """Point estimates and 95% CI. Pixels of one block are not independent, so the bootstrap resamples whole
    blocks: each draw picks n_blocks blocks with replacement and sums their confusion matrices.
    Output: table with one row per metric: value, ci_low (2.5% quantile of the draws), ci_high (97.5% quantile).
    Example: 3 blocks, draw [0, 0, 2] -> weights [2, 0, 1]: block 0 counted twice, block 1 left out."""
    blocks = sorted(oof["block_id"].unique(), key=str)
    cm_pix = block_confusions(oof, blocks)
    point = metrics_from_confusion(cm_pix.sum(0))                        # all pixels together
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.stack([np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
                      for _ in range(n_boot)])                           # [n_boot, n_blocks]: times each block is drawn
    # tensordot(w [n_blocks], cm_pix [n_blocks, 2, 2], 1) = sum over blocks of w x matrix -> one 2 x 2 per draw
    boot = pd.DataFrame([metrics_from_confusion(np.tensordot(w, cm_pix, 1)) for w in draws])
    rows = [{"metric": k, "value": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
            for k, v in point.items()]
    return pd.DataFrame(rows)


def score_groups(oof):
    """Point estimates per agricultural year and per zone (no confidence intervals); pixels without a zone are
    skipped. Output: one row per group value with its pixel count and the metrics of metrics_from_confusion."""
    rows = []
    for col in ["season", "zone"]:
        for value, g in oof.groupby(col):
            if col == "zone" and value == "":
                continue
            blocks = sorted(g["block_id"].unique(), key=str)
            m = metrics_from_confusion(block_confusions(g, blocks).sum(0))
            rows.append({"group": col, "value": value, "pixels": len(g), **m})
    return pd.DataFrame(rows)


# =====================================================================================================================
# OUTPUT
# =====================================================================================================================
# Writes everything of one run (one strategy and fraction) to results/<region>/<strategy>_p<percent>/: out-of-fold
# predictions, metrics with confidence intervals, metrics per group, training history, label subset, confusion
# figure, run settings and log. report.py reads these files for the figures and paired tests.
def results_dir(run):
    """Output folder of the run, e.g. results/morocco/lora_p025/ (results_quick/ for a quick test); created if
    needed."""
    d = EXP_DIR / ("results_quick" if QUICK_TEST else "results") / REGION / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logger(out_dir):
    """Messages go to the screen and to run.log."""
    log = logging.getLogger(str(out_dir))
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(Path(out_dir) / "run.log", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def git_commit():
    """Code version of the run (written to run_config.json)."""
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "experiments"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return c + (" (uncommitted changes)" if dirty else "")
    except OSError:
        return ""


def plot_confusion(oof, path):
    """Confusion matrix figure (PNG): each row (true class) shows the share of its pixels predicted as each class,
    with the pixel count in brackets; the diagonal is the recall of each class."""
    import matplotlib
    # "Agg": draw to a file without a screen (the cluster has none)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
    extra_tables: {file name: DataFrame}, here training_history.csv and (FRACTION < 1) label_subset.csv."""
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


# =====================================================================================================================
# MAIN
# =====================================================================================================================
# Picks the model set-up for STRATEGY and starts the 5-fold spatial cross-validation. Output folder name: strategy
# and percentage of training parcels, e.g. "finetune_p010" for fine-tuning with 10% of the parcels.
def build(train_rows, df, X, info):
    """A new model for one round / seed, following STRATEGY.
    frozen: encoder locked; lora: encoder locked + adapters (rank 16, alpha 32) on qkv, fc1, fc2; finetune: pretrained
    encoder, all weights trainable; scratch: random encoder, all weights trainable. The arguments (training rows,
    pixel table, pixel series, info) are part of the common interface of run_tile_experiment and are not used here."""
    if STRATEGY == "frozen":
        return PrithviSegmenter(frozen=True)
    if STRATEGY == "lora":
        return PrithviSegmenter(frozen=True, lora_rank=LORA_RANK, lora_alpha=LORA_ALPHA, lora_targets=LORA_TARGETS)
    return PrithviSegmenter(frozen=False, pretrained=STRATEGY == "finetune")    # finetune or scratch


if __name__ == "__main__":
    if STRATEGY not in ("frozen", "lora", "finetune", "scratch"):
        raise SystemExit(f"unknown STRATEGY {STRATEGY}")
    run_name = f"{STRATEGY}_p{round(FRACTION * 100):03d}"              # e.g. 0.25 -> "lora_p025"
    run_tile_experiment(run_name, build,
                        {"experiment": "E05", "encoder": "prithvi", "strategy": STRATEGY, "pretrained": STRATEGY != "scratch",
                         "encoder_trained": {"frozen": "no", "lora": "adapters"}.get(STRATEGY, "all"),
                         **({"lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "lora_targets": list(LORA_TARGETS)}
                            if STRATEGY == "lora" else {}),
                         "temporal_head": "ltae", "decoder": "UPerNet"})
