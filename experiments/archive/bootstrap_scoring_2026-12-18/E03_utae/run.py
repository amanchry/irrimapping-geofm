"""
E03_utae/run.py  —  E03: U-TAE trained from scratch on the 128 px tiles
======================================================================

Self-contained: this file holds every line the experiment runs (no project imports), so it can be read top to
bottom. Packages: numpy, pandas, torch, rasterio, matplotlib.

Question: does a spatio-temporal network trained from scratch on the whole tile beat the pixel models (E01, E02)?
It is also the reference for the frozen foundation models (E04): what pretraining adds beyond spatial context.
Two classes: irrigated, rainfed.

How the script works, step by step
----------------------------------
The entry point (bottom of the file) calls run_tile_experiment("utae", build, settings), which runs:
 1. load_samples: reads the labelled pixel table of every agricultural year -> df (one row per labelled pixel:
    label, parcel, fold, 20 km block, tile_id, row/col inside the tile, ...) and X [N pixels, 12 months, 19 values]
    int16. Only df and the band statistics of X are used here; the image input itself is read from the tiles.
 2. TileTable: groups the labelled pixels by tile, so each tile knows which of its pixels carry a label.
 3. rounds: the 5-fold spatial cross-validation (3 folds train / 1 validation / 1 test, rotated so every fold is
    tested once; folds are made of 20 km blocks so train and test pixels are spatially apart).
 4. For each round: three TileDatasets (training, validation, test tiles). One item = one tile:
    image [12 months, 12 bands, 128, 128] and target [128, 128] with -1 at every pixel that is not a labelled
    pixel of the allowed folds.
 5. class_weights: loss weight per class from the training pixels (N / (2 * N_class)), because rainfed pixels
    are the rare class and would otherwise be ignored by the model.
 6. For each of N_SEEDS seeds: build -> a new UTAE whose input standardisation (band mean / std) comes from the
    training pixels of the round (s2_series + standardiser); train_tile_model -> trains it with early stopping on
    the validation macro-F1 (mean of the F1 of irrigated and rainfed); predict_tiles -> class probabilities
    [n test pixels, 2] read at the labelled test pixels. The probabilities of the seeds are averaged, which makes
    the result less dependent on one random initialisation.
 7. After the 5 rounds every labelled pixel has an out-of-fold prediction (made by a model that never saw its
    fold). save_run writes them, the metrics with block-bootstrap 95% confidence intervals (score: whole 20 km
    blocks are resampled, because neighbouring pixels are not independent), metrics per year / zone, the confusion
    figure, the run settings and the training history.

How a tile model uses the pixel labels
--------------------------------------
The model sees a whole 128 x 128 px tile (1.28 km, 12 months) and gives class scores for every pixel. The labels
are the same sampled pixels as in E01 / E02 (at most 100 inner pixels per parcel): they are written into a
128 x 128 target map that is -1 (ignored) everywhere else, so the loss is computed only at those pixels. The
out-of-fold prediction of a pixel is read from the prediction of its tile at its (row, col).

Model (U-TAE; Garnot & Landrieu 2021, the configuration of the PASTIS benchmark)
---------------------------------------------------------------
Input: the 12 Sentinel-2 bands of the 12 months, standardised per band with the training pixels of the round;
missing months -> 0 (0 = the band mean after standardisation, so a missing value does not push the model in either
direction) and masked in the temporal attention. A convolutional encoder (widths 64-64-64-128) runs on
every month separately and halves the size 3 times (128 -> 16 px); an L-TAE (16 heads, d_k 4, d_model 256) at the
coarsest level weighs the months per pixel; its attention masks also combine the months at every finer level; a
convolutional decoder (32-32-64-128) brings the map back to 128 x 128.
"Width" = number of feature channels: each convolution layer learns that many filters, and every filter produces
one feature map (e.g. 64 maps of 128 x 128 px). The first filters respond to simple patterns (band contrasts,
edges); deeper ones, on the coarser maps, combine them into larger patterns (field shapes, parcel groups).
Shape walk-through for one batch of B tiles and T = 12 months:
    input [B, 12, 12, 128, 128] -> encoder per month: [B*12, 64, 128, 128] -> [B*12, 64, 64, 64]
    -> [B*12, 64, 32, 32] -> [B*12, 128, 16, 16] -> L-TAE per 16 x 16 cell: [B, 128, 16, 16] + attention
    [B, 16 heads, 12, 16, 16] -> decoder: [B, 64, 32, 32] -> [B, 32, 64, 64] -> [B, 32, 128, 128]
    -> class scores [B, 2, 128, 128].

Training: masked cross-entropy at the sampled pixels of the training folds (class weights), AdamW lr 1e-3,
batch 4 tiles, random flips / rotations, early stopping on the validation pixels' macro-F1 (patience 10, at most
100 epochs); N_SEEDS seeds per round.
(One epoch = one pass over all training tiles. Early stopping keeps the epoch with the best validation macro-F1 and
stops after 10 epochs without improvement, so the model is not trained until it memorises the training pixels.)

Output: experiments/E03_utae/results/<region>/utae/ (as E01, plus training_history.csv)

Run (GPU)
---------
    python experiments/E03_utae/run.py
    # cluster: sbatch --export=ALL,SCRIPT=experiments/E03_utae/run.py,EXPERIMENT_REGION=morocco jobs/step_gpu.sbatch
"""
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
    """A setting can be overridden from the job (sbatch --export=EXPERIMENT_<NAME>=...); otherwise the default."""
    v = os.environ.get(f"EXPERIMENT_{name}")               # e.g. EXPERIMENT_REGION=utah
    if v is None or v == "":
        return default                                      # not set: use the value written below
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")            # "1" / "true" -> True
    return type(default)(v) if default is not None else v  # convert to the type of the default (str, int, float)


# ================================ SETTINGS ================================
# Everything that can be tuned is set here (no command-line arguments). REGION and QUICK_TEST can also be set from
# the cluster job through environment variables (env_setting above).
EXP_DIR = Path(__file__).resolve().parent                  # experiments/E03_utae/
ROOT = Path(__file__).resolve().parents[2]                 # project folder
REGION = env_setting("REGION", "morocco")
LR = 1e-3                                                  # learning rate: size of each weight update of AdamW
WEIGHT_DECAY = 1e-4                                        # small pull of the weights towards 0 (against overfitting)
BATCH = 4                                                  # tiles per step
EPOCHS, PATIENCE = 100, 10
# 3 seeds: a network trained from random initial weights gives slightly different results each time; averaging
# 3 trainings makes the reported result less dependent on that chance.
N_SEEDS = 3                                                # seeds SEED, SEED + 1000, SEED + 2000
SEED = 42
WORKERS = 8                                                # data-loading processes
QUICK_TEST = env_setting("QUICK_TEST", False)
QUICK_TILES = 60                                           # quick test: about 60 tiles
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

# Where the network runs: an NVIDIA GPU ("cuda"), an Apple GPU ("mps") or the CPU. Mixed precision computes most
# layers in 16-bit bfloat16 numbers, which halves the memory and speeds up training with no visible loss of accuracy.
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
AMP = DEVICE == "cuda"                                     # bfloat16 mixed precision on the GPU

if QUICK_TEST:                                             # small, fast version of the whole run
    EPOCHS, PATIENCE, N_SEEDS, WORKERS, BATCH = 2, 1, 1, 0, 2


# =====================================================================================================================
# LABELLED PIXELS
# =====================================================================================================================
# Reads the labelled pixels (the same ones as E01 / E02). In this tile experiment the pixel table df gives, for every
# label, its class, fold, 20 km block and position (tile_id, row, col); X is used only to compute the band mean /
# std for standardisation. The image the model sees is read later, tile by tile (TileDataset).
def load_samples(region, quick=False, seed=42):
    """Pixel table df (one row per labelled pixel) and the pixel series X [N, 12 months, 19 bands] int16.
    The pixel files come from data_training_prep/06_make_pixel_samples.py, one folder per agricultural year.
    Inputs: region name; quick = keep only 20,000 random pixels (quick test); seed of that random choice.
    Returns (df, X, info): info holds the band names per month ("month_bands"), the nodata value and the first
    month of the agricultural year ("start_month")."""
    dfs, xs, info = [], [], None
    for season in SEASONS[region]:                                       # e.g. "2023/24", then "2024/25"
        d = ROOT / "outputs" / region / "data_training_prep" / "04_pixel_samples" / season.replace("/", "-")
        if not (d / "pixels.parquet").exists():
            raise SystemExit(f"{d}/pixels.parquet not found: run data_training_prep/06_make_pixel_samples.py "
                             f"for {region} {season} first")
        df = pd.read_parquet(d / "pixels.parquet")                       # label, parcel, fold, block, zone, tile, row/col ...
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
        # sorted indices keep the original row order of df and X
        pick = np.sort(np.random.default_rng(seed).choice(len(df), 20000, replace=False))
        df, X = df.iloc[pick].reset_index(drop=True), X[pick]
    df["parcel_key"] = df["season"] + "|" + df["parcel_id"].astype(str)  # unique parcel id across the years
    return df, X, info


def s2_series(X, info):
    """[N, 12, 12] float32 reflectance x 10,000 of the 12 Sentinel-2 bands; NaN where the month has no clear
    observation (no clear scene in the month, or a nodata value).
    Input X [N, 12, 19] int16 from load_samples. Here it is used only to compute the band statistics (build), so
    missing months must be NaN: np.nanmean / np.nanstd then skip them instead of mixing nodata values into the mean."""
    mb = info["month_bands"]                                             # names of the 19 values per month
    s = X[:, :, [mb.index(b) for b in S2_BANDS]].astype(np.float32)      # keep the 12 S2 bands
    bad = (s == info["nodata"]).any(axis=2)                              # [N, 12] month with a nodata band
    if "S2_NCLEAR" in mb:
        bad |= X[:, :, mb.index("S2_NCLEAR")] <= 0                       # or no clear observation in that month
    # boolean mask [N, 12] on a [N, 12, 12] array: selects whole months, so all 12 bands of a bad month become NaN
    s[bad] = np.nan                                                      # the whole month becomes missing
    return s


def standardiser(train_values):
    """Per-channel mean / std over the training pixels (last axis = channel), ignoring NaN.
    Input [N, 12 months, 12 bands] -> two arrays of 12 values (one per band). Standardising, (value - mean) / std,
    puts all bands on a similar scale (around 0, spread 1), which networks need to train well. Only training pixels
    are used, so nothing of the validation or test folds leaks into the model."""
    flat = train_values.reshape(-1, train_values.shape[-1])              # [N * 12 months, 12 bands]
    mean, std = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
    std = np.where(std > 0, std, 1.0)                                    # a constant channel: no division by 0
    return mean.astype(np.float32), std.astype(np.float32)


# =====================================================================================================================
# VALIDATION ROUNDS
# =====================================================================================================================
# Defines which folds train, validate and test in each of the 5 rounds. The folds are groups of 20 km blocks, so the
# test pixels are spatially separated from the training pixels (a fair test of mapping new areas). The validation
# fold is used only for early stopping; the test fold only for the final out-of-fold predictions.
# Example: round 1 (k = 0) trains on folds 2, 3, 4, validates on fold 1 and tests fold 0.
def rounds():
    """5-fold spatial cross-validation: (round, training folds, validation fold, test fold). Round k tests fold k,
    validates on fold k+1 and trains on the other 3; over 5 rounds every fold is tested once (the fold rotation of
    the PASTIS benchmark, Garnot & Landrieu 2021)."""
    for k in range(N_FOLDS):
        val = (k + 1) % N_FOLDS
        yield k, [f for f in range(N_FOLDS) if f not in (k, val)], val, k


# =====================================================================================================================
# TILES: the image input of the tile models
# =====================================================================================================================
# The tile store (data_training_prep/03_plan_tiles.py, 04_cut_tiles.py) holds one GeoTIFF per 128 x 128 px tile
# (1.28 km): <tile_id>_img.tif with 12 months x 19 bands. Every labelled pixel of the pixel table knows its tile
# (tile_id) and its position in it (row, col), so the labels can be written into a 128 x 128 target map.
# This part reads the tiles from disk, turns them into (image, target) pairs and groups them into batches; the
# batches go to the training loop (train_tile_model) and to the prediction (predict_tiles).
def tile_root():
    """Folder of the tile store of the region (tiles/ and tiles_info.json)."""
    return ROOT / "outputs" / REGION / "data_training_prep" / "03_tiles_128px" / "agyear"


def month_positions(n_months=12):
    """Day of the agricultural year at the middle of each month (for the L-TAE's time encoding).
    12 months -> [15, 45, 75, ..., 349] (30.44 = mean month length in days). The L-TAE turns these days into a
    "date code" so it knows which month each image comes from."""
    return [int(15 + 30.44 * m) for m in range(n_months)]


def month_dates(season, start_month, n_months=12):
    """15th of each month of an agricultural year, e.g. '2023/24' with start 9 -> 2023-09-15 ... 2024-08-15.
    Used for the meta dictionary of each tile; U-TAE itself does not read it (it uses month_positions)."""
    y0 = int(season[:4])
    # month m counted from the start month: (start - 1 + m) // 12 adds a year after December, % 12 + 1 is the month
    return [pd.Timestamp(y0 + (start_month - 1 + m) // 12, (start_month - 1 + m) % 12 + 1, 15) for m in range(n_months)]


class TileTable:
    """The labelled pixels grouped by tile: which rows of the pixel table lie in which tile.
    Input: the pixel table df and the first month of the agricultural year. Shared by the three TileDatasets of a
    round, which then only differ in the tiles they read and the folds whose labels enter the target."""

    def __init__(self, df, start_month):
        self.df = df
        self.groups = df.groupby("tile_id").indices                      # tile_id -> row numbers of df
        first = df.groupby("tile_id").agg(season=("season", "first"), lat=("lat", "mean"), lon=("lon", "mean"))
        self.meta = first                                                # year and centre (lat, lon) of each tile
        self.start_month = start_month                                   # 9 = the agricultural year starts in September

    def tiles_with(self, folds):
        """Tiles that hold at least one labelled pixel of the given folds (sorted list of tile_id).
        A tile whose labels all belong to other folds is skipped: it would add no loss and no prediction."""
        f = self.df["fold"].to_numpy()
        return sorted(t for t, idx in self.groups.items() if np.isin(f[idx], folds).any())


class TileDataset(torch.utils.data.Dataset):
    """One item = one tile: image x [12 months, 12 bands, 128, 128] (reflectance x 10,000, NaN = no clear
    observation), target [128, 128] (0 irrigated, 1 rainfed, -1 = no label / ignored) and the dates / location.
    Only the labelled pixels of `folds` enter the target: in training the training folds, in validation the
    validation fold, in testing the test fold. All other pixels of the tile are still in the image (context).
    A torch Dataset only needs __len__ (number of items) and __getitem__ (item number i); the DataLoader (loader
    below) calls __getitem__ in parallel worker processes and stacks the items into batches with collate.
    augment=True (training only) turns and mirrors each tile at random, so the model sees more varied examples."""

    def __init__(self, table, tiles, folds, augment=False):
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

    def __len__(self):
        return len(self.tiles)

    def read(self, tile_id):
        """Image of one tile: [12 months, 12 S2 bands, 128, 128] float32, NaN where the month has no clear
        observation at that pixel (no clear scene, or a nodata value in any band)."""
        import rasterio
        with rasterio.open(self.dir / f"{tile_id}_img.tif") as src:
            a = src.read()                                               # [12 x 19, 128, 128]
        a = a.reshape(self.n_months, self.n_bands, *a.shape[1:])         # [12 months, 19 bands, 128, 128]
        s2 = a[:, self.s2_idx].astype(np.float32)                        # [12, 12, 128, 128]
        bad = (a[:, self.nclear_idx] <= 0) | (s2 == self.nodata).any(1)  # [12, 128, 128] no clear observation
        # bad[:, None] is [12, 1, 128, 128]; broadcast_to repeats it over the 12 bands -> a mask of the shape of s2
        s2[np.broadcast_to(bad[:, None], s2.shape)] = np.nan             # -> NaN in every band of that month
        return s2

    def __getitem__(self, i):
        """Item i: (image [12, 12, 128, 128], target [128, 128] int64, meta dict, i). The index i is returned so
        the prediction can find the tile (and its labelled pixels) again after batching."""
        tile_id = self.tiles[i]
        x = self.read(tile_id)
        target = np.full(x.shape[-2:], -1, dtype=np.int64)               # 128 x 128, all "ignore"
        idx = self.table.groups[tile_id]                                 # labelled pixels in this tile ...
        idx = idx[np.isin(self.fold[idx], self.folds)]                   # ... of the allowed folds only
        target[self.rows[idx], self.cols[idx]] = self.labels[idx] - 1    # write their class: 0 irrigated, 1 rainfed
        if self.augment:                                                 # training: random rotation / flip
            # a field is still the same field when the tile is turned or mirrored, so these copies are valid
            # training examples; axes (2, 3) of x are the image rows / columns (axes 0, 1 are month and band)
            k = np.random.randint(4)                                     # 0, 90, 180 or 270 degrees
            x, target = np.rot90(x, k, axes=(2, 3)), np.rot90(target, k) # image and target turned together
            if np.random.rand() < 0.5:                                   # half of the time: mirror left-right
                x, target = x[..., ::-1], target[..., ::-1]
        m = self.table.meta.loc[tile_id]
        dates = month_dates(m["season"], self.table.start_month, self.n_months)
        meta = {"latlon": np.array([m["lat"], m["lon"]], dtype=np.float32),             # tile centre
                "year_doy": np.array([[d.year, d.dayofyear] for d in dates], dtype=np.float32),   # date of each month
                "week": np.array([d.isocalendar().week for d in dates], dtype=np.float32)}
        # rot90 / [::-1] return "views" with unusual memory strides that torch cannot take; this makes plain copies
        return np.ascontiguousarray(x), np.ascontiguousarray(target), meta, i


def collate(batch):
    """Stack the tiles of a batch: x [B, 12, 12, 128, 128], y [B, 128, 128], meta (dict of [B, ...]).
    Input: a list of B items from TileDataset.__getitem__. torch.from_numpy turns a numpy array into a torch tensor
    (the array type the network works with) without copying it. The tile indices are returned as a plain list."""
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
    Yields batches (x, y, meta, ids) built by collate. shuffle=True (training) gives a new random tile order every
    epoch and drops an incomplete last batch; pin_memory speeds up the copy to the GPU; persistent_workers keeps
    the reading processes alive between epochs instead of restarting them."""
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=WORKERS, collate_fn=collate,
                                       drop_last=shuffle and len(ds) > batch, pin_memory=DEVICE == "cuda",
                                       persistent_workers=WORKERS > 0, timeout=LOADER_TIMEOUT if WORKERS > 0 else 0)


# =====================================================================================================================
# BUILDING BLOCKS: L-TAE and the convolution unit
# =====================================================================================================================
# Two reusable parts of the network. The L-TAE decides, for every location, how much each month counts (attention
# weights) and summarises the 12 months into one vector. conv_gn is the basic image layer of the encoder and decoder.
# In PyTorch a network part is a class derived from nn.Module: __init__ creates its layers (with learnable
# weights), forward(...) says what happens to the data; calling model(x) runs forward.
class LTAE(nn.Module):
    """Lightweight temporal attention encoder (Garnot & Landrieu 2020): turns a series of 12 monthly vectors into
    one vector. x [B, T, d_in], mask [B, T] (True = month observed) -> features [B, d_out], attention [B, heads, T].
    In U-TAE, "B" here is every 16 x 16 cell of every tile (B tiles x 256 cells), d_in = 128, d_k = 4, d_out = 128.
    Idea: each of the 16 heads has one learned "query" (a vector describing what that head looks for in the series).
    Each month gets a "key" from its features; the match of query and key gives a score per month, softmax turns
    the 12 scores into weights that sum to 1, and the output is the weighted sum of the months. The heads work in
    parallel, each on its own group of channels, so different heads can focus on different months."""

    def __init__(self, d_in, positions, n_head=16, d_k=8, d_model=256, mlp=(256, 128), dropout=0.2, T=1000):
        super().__init__()
        self.n_head, self.d_k = n_head, d_k
        # Linear = a learned matrix multiplication applied to each month vector (128 -> 256 values here);
        # LayerNorm rescales each vector to mean 0 / spread 1, which keeps training stable
        self.inconv = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model))   # d_in -> d_model per month
        # Sinusoidal date code: each month position is written as sin / cos waves of different lengths (T = 1000
        # sets the longest wave), so nearby dates get similar codes. The same 16-value code is repeated for all
        # 16 heads -> [12, 256], added to the month vectors so the attention knows each month's date.
        pos = torch.tensor(positions, dtype=torch.float32)[:, None]      # day of the year of each month
        div = torch.pow(T, 2 * (torch.arange(d_model // n_head) // 2) / (d_model // n_head))
        table = pos / div
        table[:, 0::2], table[:, 1::2] = torch.sin(table[:, 0::2]), torch.cos(table[:, 1::2])
        # register_buffer: stored with the model and moved to the GPU with it, but fixed (not learned)
        self.register_buffer("pe", table.repeat(1, n_head))              # [T, d_model] sinusoidal "when" code
        # nn.Parameter: a learned tensor; [16 heads, d_k] random start, scaled by 1/sqrt(d_k) to keep scores small
        self.query = nn.Parameter(torch.randn(n_head, d_k) * d_k ** -0.5)   # one learned question per head
        self.fc_k = nn.Linear(d_model, n_head * d_k)                     # keys: what each month offers
        # small fully connected network (MLP) applied to the combined vector: 256 -> 256 -> 128 in U-TAE;
        # ReLU sets negative values to 0, which lets the layers learn non-linear relations
        layers, d = [], d_model
        for h in mlp:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers)
        # dropout (training only): sets 20% of the output values to 0 at random, so the model cannot rely on a
        # few single values; this reduces overfitting. In model.eval() mode it does nothing.
        self.dropout = nn.Dropout(dropout)
        self.d_out = d

    def forward(self, x, mask=None):
        """x [B, T, d_in], mask [B, T] -> (features [B, d_out], attention weights [B, heads, T])."""
        b, t, _ = x.shape
        h = self.inconv(x) + self.pe[:t]                                 # month vector + its date code
        k = self.fc_k(h).view(b, t, self.n_head, self.d_k)               # keys [B, T, 16 heads, d_k]
        # einsum: for each head, dot product of every month's key with the head's query -> [B, heads, T];
        # dividing by sqrt(d_k) keeps the scores in a range where softmax does not saturate
        s = torch.einsum("bthd,hd->bht", k, self.query) / math.sqrt(self.d_k)   # score of each month per head
        if mask is not None:
            s = s.masked_fill(~mask[:, None, :], -1e4)                   # months without data get ~0 weight
        # softmax: exp(score) / sum of exp(scores) -> positive weights that sum to 1; a score of -1e4 gives ~0
        att = torch.softmax(s.float(), dim=-1).to(h.dtype)               # weights over the 12 months (sum 1)
        v = h.view(b, t, self.n_head, -1)                                # [B, T, 16 heads, 16]: 256 = 16 x 16
        z = torch.einsum("bht,bthc->bhc", att, v).reshape(b, -1)         # weighted sum of the months -> [B, 256]
        return self.dropout(self.mlp(z)), att


def conv_gn(cin, cout, k=3):
    """Convolution + group normalisation + ReLU (the unit of the decoders).
    [n, cin, H, W] -> [n, cout, H, W]: the convolution slides cout learned k x k filters (3 x 3 px) over the image;
    each filter combines all cin input channels in its 3 x 3 window into one output map (padding keeps H x W).
    GroupNorm rescales groups of channels to mean 0 / spread 1 (stable training, independent of the batch size).
    Used in the U-TAE encoder as well as in its decoder."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.GroupNorm(min(16, cout // 4), cout),
                         nn.ReLU(inplace=True))

# =====================================================================================================================
# MODEL: U-TAE
# =====================================================================================================================
# The network: a U-shaped encoder-decoder (U-Net style) with temporal attention. The encoder shrinks each monthly
# image step by step so that each cell sees a larger area; the L-TAE combines the months at the coarsest level; the
# decoder enlarges the map back to 128 x 128 and adds the finer encoder maps ("skip connections") so field edges
# stay sharp. It hands class scores per pixel to the training loop.
class UTAE(nn.Module):
    """U-TAE (Garnot & Landrieu 2021): a shared convolutional encoder per month, L-TAE at the coarsest level giving
    one attention mask per head and pixel, the masks (upsampled) aggregate the skip features of every level over
    time (channel groups = heads), and a convolutional decoder. Input [B, T, 12, H, W] reflectance (NaN = missing)
    -> class scores [B, 2, H, W].
    in_ch = 12 bands; enc / dec = channel widths per level (finest level first); n_head, d_k, d_model = L-TAE size;
    mean, std = 12 band statistics of the training pixels (from build). The class scores ("logits") are not yet
    probabilities: softmax turns them into p(irrigated), p(rainfed) per pixel."""

    def __init__(self, in_ch, enc=(64, 64, 64, 128), dec=(32, 32, 64, 128), n_head=16, d_k=4, d_model=256,
                 n_classes=N_CLASSES, mean=None, std=None):
        super().__init__()
        # band statistics as fixed buffers of shape [1, 1, 12, 1, 1], so they broadcast over [B, T, 12, H, W]
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, -1, 1, 1))   # band means
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, -1, 1, 1))     # band stds
        self.n_head = n_head
        self.in_conv = nn.Sequential(conv_gn(in_ch, enc[0]), conv_gn(enc[0], enc[0]))   # 12 bands -> 64 channels
        # 3 down steps. Each: a 4 x 4 convolution with stride 2 (moves 2 px at a time) halves height and width,
        # then two conv_gn change the width: step 1 64 -> 64 ch (128 -> 64 px), step 2 64 -> 64 ch (64 -> 32 px),
        # step 3 64 -> 128 ch (32 -> 16 px). One 16 x 16 cell then summarises 8 x 8 px = 80 x 80 m.
        self.downs = nn.ModuleList([nn.Sequential(nn.Conv2d(enc[i], enc[i], 4, 2, 1), nn.GroupNorm(16, enc[i]),
                                                  nn.ReLU(inplace=True), conv_gn(enc[i], enc[i + 1]),
                                                  conv_gn(enc[i + 1], enc[i + 1])) for i in range(3)])  # 128 -> 64 -> 32 -> 16 px
        self.ltae = LTAE(enc[3], month_positions(), n_head=n_head, d_k=d_k, d_model=d_model, mlp=(d_model, dec[3]),
                         dropout=0.2)                                    # months -> one vector per 16 x 16 cell
        # 3 up steps, each with:
        #   "up":   transposed convolution (the reverse of the stride-2 convolution) doubles height and width and
        #           sets the width to dec[i]: 128 -> 64 ch (16 -> 32 px), 64 -> 32 ch (32 -> 64 px),
        #           32 -> 32 ch (64 -> 128 px)
        #   "skip": 1 x 1 convolution (a learned mix of channels, pixel by pixel) on the month-combined encoder map
        #   "conv": two conv_gn on [up, skip] stacked along the channels (dec[i] + enc[i] -> dec[i])
        self.ups = nn.ModuleList()
        for i in (2, 1, 0):                                              # decoder: 16 -> 32 -> 64 -> 128 px
            self.ups.append(nn.ModuleDict({
                "up": nn.Sequential(nn.ConvTranspose2d(dec[i + 1], dec[i], 4, 2, 1), nn.GroupNorm(8, dec[i]), nn.ReLU(inplace=True)),
                "skip": nn.Conv2d(enc[i], enc[i], 1),
                "conv": nn.Sequential(conv_gn(dec[i] + enc[i], dec[i]), conv_gn(dec[i], dec[i]))}))
        self.out = nn.Sequential(conv_gn(dec[0], 32), nn.Conv2d(32, n_classes, 1))   # 2 class scores per pixel

    def forward(self, x, meta=None):
        """x [B, T=12, 12 bands, 128, 128] (NaN = missing) -> class scores [B, 2, 128, 128].
        meta (dates, location) is accepted for a common interface with the other tile models but not used: the
        month dates enter through the fixed month_positions of the L-TAE."""
        b, t = x.shape[:2]
        # isnan(x).any(2): [B, T, H, W] pixel missing in some band; flatten(2) -> [B, T, H*W]; all(2) -> [B, T]
        # month missing at every pixel; ~ -> the month has at least one clear pixel in the tile
        valid_t = ~torch.isnan(x).any(2).flatten(2).all(2)                 # [B, T] month with any clear pixel
        valid_t = valid_t | ~valid_t.any(1, keepdim=True)                # a tile never observed: use all months
        # missing -> 0, i.e. the band mean of the training pixels: a neutral value; convolutions cannot handle NaN
        x = torch.nan_to_num((x - self.mean) / self.std, nan=0.0)        # standardise; missing -> 0
        # flatten(0, 1): [B, T, 12, 128, 128] -> [B*T, 12, 128, 128], so the 12 months are treated as 12 separate
        # images by the same encoder weights (shared encoder); result [B*T, 64, 128, 128]
        h = self.in_conv(x.flatten(0, 1))                                # every month through the same encoder
        feats = [h]
        for d in self.downs:
            h = d(h)
            feats.append(h)                                              # keep each level for the skip connections
        # feats: [B*T, 64, 128, 128], [B*T, 64, 64, 64], [B*T, 64, 32, 32], [B*T, 128, 16, 16]
        c, hh, ww = h.shape[1:]                                          # 128 channels, 16 x 16 cells
        # [B*T, 128, 16, 16] -> [B, T, 128, 16, 16] -> [B, 16, 16, T, 128] -> [B*256, T, 128]: the 12-month
        # feature series of each cell becomes one row for the L-TAE
        seq = h.view(b, t, c, hh, ww).permute(0, 3, 4, 1, 2).reshape(b * hh * ww, t, c)   # one series per cell
        # the month mask [B, T] is repeated for the 256 cells of each tile -> [B*256, T];
        # z [B*256, 128] one vector per cell, att [B*256, 16 heads, T] month weights per cell
        z, att = self.ltae(seq, valid_t.repeat_interleave(hh * ww, 0))
        out = z.view(b, hh, ww, -1).permute(0, 3, 1, 2)                  # [B, 128, 16, 16]
        att = att.view(b, hh, ww, self.n_head, t).permute(0, 3, 4, 1, 2)    # [B, heads, T, h, w]
        # Decoder, from coarse to fine. At each level the encoder map still has 12 months; the attention weights
        # (computed at 16 x 16) are enlarged to that level's size and used to combine its months into one map.
        # Head h weights channel group h: 64 channels / 16 heads = 4 channels per head at every skip level.
        for level, block in zip((2, 1, 0), self.ups):
            s = feats[level]                                             # encoder features of this level, all months
            cs, hs, ws = s.shape[1:]                                     # e.g. level 2: 64 channels, 32 x 32 px
            # att [B, 16, T, 16, 16] -> [B, 16*T, 16, 16] -> bilinear resize to hs x ws -> [B, 16, T, hs, ws]
            a = F.interpolate(att.flatten(1, 2), size=(hs, ws), mode="bilinear", align_corners=False).view(b, self.n_head, t, hs, ws)
            s = s.view(b, t, self.n_head, cs // self.n_head, hs, ws)     # [B, T, 16 heads, 4 channels, hs, ws]
            # einsum: for every head, channel and pixel, sum over t of weight[t] x feature[t] -> [B, cs, hs, ws]
            agg = torch.einsum("bhtyx,bthcyx->bhcyx", a, s).reshape(b, cs, hs, ws)   # months combined with the attention
            up = block["up"](out)                                        # decoder map, twice the size
            out = block["conv"](torch.cat([up, block["skip"](agg)], 1))  # + the combined skip features
        # out after the 3 levels: [B, 64, 32, 32] -> [B, 32, 64, 64] -> [B, 32, 128, 128]
        return self.out(out)                                             # [B, 2, 128, 128] class scores


# =====================================================================================================================
# TRAINING AND PREDICTION
# =====================================================================================================================
# Trains one U-TAE per round and seed on the training tiles, checks it after every epoch on the validation pixels
# (early stopping), and reads its predictions at the labelled test pixels. run_tile_experiment loops over the
# 5 rounds and the seeds and collects the out-of-fold probabilities that go to the metrics and output part.
def class_weights(y):
    """Loss weight per class, inversely proportional to its pixel count, mean 1: N / (2 * N_class).
    With 89% irrigated pixels: irrigated ~0.56, rainfed ~4.4, so a wrong rainfed pixel costs ~8x more.
    Input y: labels (1 / 2) of the training pixels -> array [2]. Without the weights the model could reach 89%
    accuracy by calling everything irrigated; the weights make both classes count equally in the loss.
    A class absent from y gets weight 0 (np.maximum avoids a division by 0)."""
    counts = np.array([(y == c).sum() for c in CLASSES], dtype=float)
    return np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0.0)


def cpu_copy(obj):
    """Deep copy of a (nested) state dict with every tensor on the CPU.
    A state dict is the dictionary of all weights of a model (or of the optimiser's running values). A copy in CPU
    memory is a snapshot that later training steps on the GPU cannot change."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_copy(v) for v in obj)
    return obj


@torch.no_grad()
def predict_tiles(model, ds, pixel_folds):
    """Run the model over every tile of ds and read the class probabilities at the labelled pixels of
    `pixel_folds`. Returns (row numbers of df, probabilities [n, 2]).
    @torch.no_grad() (above): no gradients are recorded during prediction, which saves memory and time.
    The whole tile is predicted, but only the labelled pixels can be scored, so only they are kept."""
    model.eval()                                                         # no dropout
    table = ds.table
    for attempt in range(LOADER_RETRIES + 1):
        rows, probs = [], []
        try:
            for x, _, meta, ids in loader(ds, BATCH, False):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    # softmax over dim 1 (the 2 classes): scores -> p(irrigated), p(rainfed), summing to 1 per pixel
                    p = torch.softmax(model(x.to(DEVICE), meta).float(), 1).cpu().numpy()   # [B, 2, 128, 128]
                for j, i in enumerate(ids):                              # for each tile of the batch
                    idx = table.groups[ds.tiles[i]]                      # its labelled pixels
                    idx = idx[np.isin(ds.fold[idx], pixel_folds)]        # of the folds asked for
                    rows.append(idx)
                    # p[j] [2, 128, 128] indexed at n (row, col) pairs -> [2, n]; .T -> [n, 2]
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
    rainfed F1.
    Inputs: a new model, the training / validation TileDatasets, the validation fold, the class weights, the seed
    and the logger. Returns (model with the weights of its best epoch, list of per-epoch log rows).
    Why early stopping: a network keeps lowering its training loss for many epochs, but after some point it only
    memorises the training pixels and gets worse on new areas; the validation fold shows when that point is reached.
    Note: the "encoder." name filter below serves the foundation-model experiments (E04), whose pretrained encoder
    is called "encoder" and may be frozen. U-TAE has no part with that name, so all its weights are trained (the
    log shows encoder 0.00 M)."""
    torch.manual_seed(seed)
    np.random.seed(seed)                                                 # flips / rotations of the training tiles
    model = model.to(DEVICE)                                             # move all weights to the GPU
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]   # only the weights that learn
    enc = [p for n, p in named if n.startswith("encoder.")]
    head = [p for n, p in named if not n.startswith("encoder.")]
    log.info(f"    trainable parameters: {sum(p.numel() for _, p in named) / 1e6:.2f} M "
             f"(encoder {sum(p.numel() for p in enc) / 1e6:.2f} M, head {sum(p.numel() for p in head) / 1e6:.2f} M)")
    # AdamW: the optimiser that updates the weights after each batch, with a step size adapted per weight
    # (lr = LR) and weight decay; in U-TAE "head" holds every weight of the network
    opt = torch.optim.AdamW([{"params": head, "lr": LR}], weight_decay=WEIGHT_DECAY)
    trainable = {n for n, _ in named}
    w = np.asarray(weights, dtype=np.float64)                            # numpy copy for the validation loss
    # cross-entropy per pixel = -log(probability given to the true class), here times the class weight and
    # averaged over the labelled pixels; e.g. p(true) 0.9 -> 0.11, p(true) 0.1 -> 2.3
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE),
                                  ignore_index=-1)                       # -1 = unlabelled pixel: no loss
    y_all = train_ds.labels
    best, best_state, wait, history = -1.0, None, 0, []                  # wait = epochs since the last improvement

    def train_epoch():
        """One pass over all training tiles; returns the loss of every batch."""
        model.train()                                                    # training mode: dropout active
        losses = []
        for x, y, meta, _ in loader(train_ds, BATCH, True):              # batches of BATCH tiles, shuffled
            if (y >= 0).sum() == 0:
                continue                                                 # no labelled pixel in the batch
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):   # bfloat16 on the GPU (memory, speed)
                logits = model(x.to(DEVICE), meta)                       # [B, 2, 128, 128] class scores per pixel
            loss = loss_fn(logits.float(), y.to(DEVICE))                 # only at the labelled pixels
            # the three steps of every update: clear the gradients of the previous batch, compute for every weight
            # how the loss changes with it (backpropagation), then move every weight a small step downhill
            opt.zero_grad()
            loss.backward()                                              # gradients flow back to the trained parts
            opt.step()
            losses.append(loss.item())                                   # .item(): tensor -> Python number
        return losses

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        # state at the start of the epoch, so an epoch broken by a crashed loader worker is redone from the same point
        snap = (cpu_copy({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.") or k in trainable}),
                cpu_copy(opt.state_dict()), torch.get_rng_state())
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
                torch.set_rng_state(snap[2])
        t_train = time.time() - t0
        rows, p = predict_tiles(model, val_ds, [val_fold])               # validation pixels after this epoch
        yv = y_all[rows] - 1                                             # true class as 0 irrigated / 1 rainfed
        pred = p.argmax(1)                                               # predicted class = the larger probability
        cm = np.zeros((N_CLASSES, N_CLASSES))
        # np.add.at adds 1 at cm[true, predicted] for every pixel (unlike cm[yv, pred] += 1, repeats all count)
        np.add.at(cm, (yv, pred), 1)
        m = metrics_from_confusion(cm)
        f1, rain_f1 = m["macro_f1"], m["f1_rainfed"]
        # p[np.arange(n), yv]: for each pixel the probability of its true class; clip avoids log(0)
        nll = -np.log(np.clip(p[np.arange(len(yv)), yv], 1e-7, 1.0))      # same weighted loss as in training
        val_loss = float((w[yv] * nll).sum() / w[yv].sum())
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_macro_f1": float(f1), "val_f1_rainfed": float(rain_f1),
                        "seconds": round(time.time() - t0), "seconds_train": round(t_train)})
        # Early stopping on macro-F1 rather than on the loss: macro-F1 is the headline metric and gives the rare
        # rainfed class the same importance as the irrigated class.
        if f1 > best:                                                    # better than every earlier epoch: keep it
            best, wait = f1, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                          if not k.startswith("encoder.") or k in trainable}
        else:
            wait += 1
        log.info(f"    epoch {epoch:3d} loss {np.mean(losses):.4f} val loss {val_loss:.4f} val macro-F1 {f1:.4f} "
                 f"rainfed F1 {rain_f1:.4f} ({time.time() - t0:.0f}s){' *' if wait == 0 else ''}")
        if wait >= PATIENCE:                                             # no improvement for PATIENCE epochs: stop
            break
    model.load_state_dict(best_state, strict=False)                      # back to the best epoch
    return model, history


def run_tile_experiment(run_name, build_model, settings):
    """5-fold spatial cross-validation with a tile model. For each of the 5 rounds and each seed: build a new model, train it on
    the tiles of the training folds, stop on the validation fold, predict the tiles of the test fold. The test
    probabilities of the seeds are averaged; after 5 rounds every labelled pixel has an out-of-fold prediction.
    Inputs: run_name (output folder name), build_model (function that returns a new model for the training rows
    of a round, here build below), settings (written to run_config.json). Output: the files written by save_run."""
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
    history = []
    for k, train_f, val_f, test_f in rounds():                           # 5 rounds
        tr_rows = np.flatnonzero(np.isin(folds, train_f))                # labelled training pixels
        train_ds = TileDataset(table, table.tiles_with(train_f), train_f, augment=True)   # their tiles, augmented
        val_ds = TileDataset(table, table.tiles_with([val_f]), [val_f])
        test_ds = TileDataset(table, table.tiles_with([test_f]), [test_f])
        w = class_weights(y[tr_rows])                                    # from the training pixels of this round
        log.info(f"  round {k + 1}: tiles train {len(train_ds):,} | val {len(val_ds):,} | test {len(test_ds):,}")
        acc = np.zeros((len(df), N_CLASSES), dtype=np.float32)          # sum of the seeds' test probabilities
        for s in range(N_SEEDS):                                         # 3 trainings with different initial weights
            sd = SEED + 1000 * s
            torch.manual_seed(sd)                                        # initial weights of the trained parts
            model = build_model(tr_rows, df, X, info)                    # a new model (encoder copy + new head)
            # (for U-TAE: a whole new U-TAE with random initial weights; the comment above refers to E04)
            model, hist = train_tile_model(model, train_ds, val_ds, val_f, w, sd, log)
            history += [dict(h, round=k + 1, seed=sd) for h in hist]
            rows, p = predict_tiles(model, test_ds, [test_f])            # test pixels of this round
            acc[rows] += p
            del model                                                    # free the GPU memory before the next seed
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        te = np.flatnonzero(folds == test_f)
        proba[te] = acc[te] / N_SEEDS                                    # mean over the seeds
    settings = dict(settings, region=REGION, lr=LR, weight_decay=WEIGHT_DECAY, batch=BATCH, epochs=EPOCHS,
                    patience=PATIENCE, n_seeds=N_SEEDS, tiles=len(table.groups))
    save_run(out_dir, df, proba, settings, log, {"training_history.csv": pd.DataFrame(history)})

# =====================================================================================================================
# METRICS WITH BLOCK-BOOTSTRAP CONFIDENCE INTERVALS
# =====================================================================================================================
# Scores the out-of-fold predictions. The metrics come from 2 x 2 confusion matrices; the 95% confidence intervals
# come from a block bootstrap: whole 20 km blocks are resampled, because neighbouring pixels are not independent
# (resampling single pixels would give intervals that are too narrow). Used by save_run, and macro-F1 also by the
# early stopping.
def metrics_from_confusion(cm_pix):
    """cm_pix: 2 x 2 pixel confusion (rows = true class, columns = predicted class). Returns macro-F1 (headline),
    overall accuracy and F1 / precision / recall per class.
    F1 of a class = 2 TP / (2 TP + FP + FN) (harmonic mean of precision and recall); macro-F1 = mean of the F1 of
    irrigated and rainfed, so the rare rainfed class counts as much as the irrigated class."""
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
    Input: oof table (label, pred, block_id per pixel) and the sorted list of block ids. Summing the matrices of
    any set of blocks gives the confusion matrix of those blocks, which makes the bootstrap fast."""
    pos = {b: i for i, b in enumerate(blocks)}                           # block id -> position in the array
    cm_pix = np.zeros((len(blocks), N_CLASSES, N_CLASSES))
    bi = oof["block_id"].map(pos).to_numpy()
    np.add.at(cm_pix, (bi, oof["label"].to_numpy() - 1, oof["pred"].to_numpy() - 1), 1)   # count every pixel
    return cm_pix


def score(oof, n_boot=N_BOOT):
    """Point estimates and 95% CI. Pixels of one block are not independent, so the bootstrap resamples whole
    blocks: each draw picks n_blocks blocks with replacement and sums their confusion matrices.
    Returns a table: metric, value (all pixels), ci_low / ci_high (2.5% and 97.5% of the n_boot draws).
    BOOT_SEED fixes the draws, so every experiment uses the same resampled block sets (paired comparisons)."""
    blocks = sorted(oof["block_id"].unique(), key=str)
    cm_pix = block_confusions(oof, blocks)
    point = metrics_from_confusion(cm_pix.sum(0))                        # all pixels together
    rng = np.random.default_rng(BOOT_SEED)
    # one draw: n_blocks random block numbers (with repeats); bincount counts how often each block was drawn,
    # e.g. [2, 0, 1, ...] = block 0 twice, block 1 not at all, block 2 once
    draws = np.stack([np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
                      for _ in range(n_boot)])                           # [n_boot, n_blocks]: times each block is drawn
    # tensordot(w, cm_pix, 1): sum over blocks of count x block matrix -> the 2 x 2 matrix of that draw
    boot = pd.DataFrame([metrics_from_confusion(np.tensordot(w, cm_pix, 1)) for w in draws])
    rows = [{"metric": k, "value": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
            for k, v in point.items()]
    return pd.DataFrame(rows)


def score_groups(oof):
    """Point estimates per agricultural year and per zone (no confidence intervals); pixels without a zone are
    skipped. Shows whether the model works equally well in both years and in every zone."""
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
# Writes everything a run produces into experiments/E03_utae/results/<region>/utae/ (results_quick/ for a quick
# test): out-of-fold predictions, metrics, confusion figure, run settings and the log, in the same format as E01 /
# E02, so the experiments can be compared pixel by pixel.
def results_dir(run):
    """Output folder of the run (created if needed)."""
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
    """Confusion matrix figure (PNG): each cell shows the share of the true class (row) and the pixel count."""
    import matplotlib
    matplotlib.use("Agg")                                                # draw to a file, no screen (cluster)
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
    Files: oof_predictions.parquet, metrics.csv, metrics_by_group.csv, the extra tables (training_history.csv),
    confusion.png and run_config.json; the headline macro-F1 and rainfed F1 with their CI go to the log."""
    oof = df[["season", "sample_idx", "label", "parcel_key", "parcel_id", "fold", "block_id", "zone", "tile_id",
              "x", "y"]].copy()
    for i, c in enumerate(CLASSES):
        oof[f"p_{CLASS_NAMES[c]}"] = proba[:, i].astype(np.float32)     # p_irrigated, p_rainfed
    oof["pred"] = np.array(CLASSES)[proba.argmax(1)]                     # predicted class = the larger probability
    oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    metrics = score(oof, 100 if QUICK_TEST else N_BOOT)                  # quick test: 100 draws are enough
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
# The experiment itself: build says how to make a new U-TAE for a round, and the entry point hands it, with the
# settings to record, to run_tile_experiment, which runs the 5-fold spatial cross-validation described above.
def build(train_rows, df, X, info):
    """A new U-TAE for one round / seed, standardised with the band statistics of the round's training pixels.
    train_rows: row numbers of the training pixels in df / X. X[train_rows] [n, 12, 19] -> s2_series [n, 12, 12]
    (NaN = missing) -> 12 band means and stds -> UTAE(12 input bands). df is not used here (common interface)."""
    mean, std = standardiser(s2_series(X[train_rows], info))
    return UTAE(12, mean=mean, std=std)


if __name__ == "__main__":
    run_tile_experiment("utae", build,
                        {"experiment": "E03", "model": "U-TAE", "encoder_widths": [64, 64, 64, 128],
                         "decoder_widths": [32, 32, 64, 128], "n_head": 16, "d_k": 4, "d_model": 256})
