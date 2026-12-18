"""
E04_frozen_geofm/run.py  —  E04: frozen geospatial foundation models + temporal head + UPerNet decoder
======================================================================================================

Packages: numpy, pandas, torch, rasterio, matplotlib; per encoder: terratorch (Prithvi, TerraMind),
claymodel (Clay), mmengine (AgriFM), huggingface_hub (TESSERA); Presto, TESSERA and AgriFM code is cloned into
external/ on the first use, the weights are kept in checkpoints/<model>/.

Question: how well do the features of a pretrained, frozen foundation model separate irrigated from rainfed
pixels, compared with the models trained from scratch (E01-E03)? Only a small head on top of the encoder is
trained. Two classes: irrigated, rainfed.

How the script works, step by step
----------------------------------
The top of the file holds the settings and the building blocks that are used more than once or that PyTorch needs
as classes / functions (dataset, model parts, the six encoders, the full model, prediction, metrics). The
experiment itself is the block at the bottom (if __name__ == "__main__":), written from start to end in the order
in which it runs:
  STEP 1. Output folder results/<region>/<encoder>/ and the log file run.log.
  STEP 2. Labelled pixels: reads the pixel table df (one row per pixel: label, parcel, fold, 20 km block, tile,
     row / col in the tile) and the pixel series X [N pixels, 12 months, 19 bands]. Only df is used for the
     labels here; the image input comes from the tiles (step 3a). Same pixels as E01-E03, so scores are
     comparable. TileTable then groups the labelled pixels by tile (tile_id -> rows of df), because the model
     works on whole tiles.
  STEP 3. The 5-fold spatial cross-validation (3 folds train / 1 validation / 1 test, rotated so every fold is
     tested once; folds are made of 20 km blocks, so training and test pixels are far apart). In every round:
     3a TileDataset: the tiles of the training, validation and test folds. One item = image
        [12 months, 12 bands, 128, 128] (NaN = no clear observation) + target map [128, 128] (0 irrigated,
        1 rainfed, -1 not labelled or not in the allowed folds).
     3b class weights: loss weight per class from the training pixels, N / (2 * N_class), so the rare rainfed
        class is not ignored by the model.
     3c for each of N_SEEDS = 3 seeds:
        - a new GeoFMSegmenter: a copy of the frozen encoder plus a new, randomly initialised head (L-TAE +
          pyramid + UPerNet, or only pyramid + UPerNet). Output: class scores [B tiles, 2, 128, 128].
        - training of the head with the masked, class-weighted cross-entropy (epochs -> batches); after every
          epoch predict_tiles scores the validation fold and the epoch with the best macro-F1 (mean of the F1 of
          irrigated and rainfed) is kept; stops early after PATIENCE epochs without improvement.
        - predict_tiles on the test tiles: the probabilities [n pixels, 2] at the labelled test pixels.
        The 3 seeds are averaged; after the 5 rounds every pixel has one out-of-fold prediction (made by a model
        that never saw its fold), proba [N, 2].
  STEP 4. Results: the out-of-fold predictions, macro-F1 / F1 / precision / recall with 95% confidence intervals
     from a block bootstrap (whole 20 km blocks resampled, because neighbouring pixels are not independent),
     metrics per year and zone, the training history, the confusion figure and the run settings.

How a tile model uses the pixel labels
--------------------------------------
The model sees a whole 128 x 128 px tile (1.28 km, 12 months) and gives class scores for every pixel. The labels
are the same sampled pixels as in E01-E03 (at most 100 inner pixels per parcel): they are written into a
128 x 128 target map that is -1 (ignored) everywhere else, so the loss is computed only at those pixels. The
out-of-fold prediction of a pixel is read from the prediction of its tile at its (row, col).

Model (ENCODER = one of six foundation models; the PANGAEA multi-temporal set-up, Marsocci et al. 2024)
-------------------------------------------------------------------------------------------------------
Image models (cut each month into patches):
  prithvi    Prithvi-EO-2.0-300M-TL: B2 B3 B4 B8A B11 B12, 16 px patches, 4 months per pass (3 passes), date + location
  clay       Clay v1.5: 10 bands, 8 px patches, one month per pass, week + location
  terramind  TerraMind-1.0-base, Sentinel-2 L2A only: 12 bands, 16 px patches, one month per pass
  -> per month one vector per patch -> L-TAE over the 12 months at every patch position -> 4-scale pyramid
     -> UPerNet -> 2 class scores per cell (40 m for 16 px patches) -> bilinear to 128 x 128 (10 m)
  agrifm     AgriFM: 10 bands, all 12 months in one pass; merges the months itself and gives a multi-scale pyramid
             -> UPerNet directly (no L-TAE)
Pixel time-series models (encode the 12-month series of every pixel on its own):
  presto     Presto: 128-d vector per pixel
  tessera    TESSERA v2 (Medium pixel student): 128-d vector per pixel
  -> 10 m feature map, average-pooled to 4 scales -> UPerNet
The encoder is frozen (its weights never change); only the L-TAE, pyramid and UPerNet are trained.

Training: masked class-weighted cross-entropy at the sampled pixels of the training folds, AdamW lr 1e-4, weight
decay 1e-4, batch 8 tiles, bfloat16, random flips / rotations, early stopping on the validation pixels' macro-F1
(patience 8, at most 50 epochs); N_SEEDS seeds per round. Scored on the same out-of-fold pixels as every other
experiment.

Output: experiments/E04_frozen_geofm/results/<region>/<encoder>/ (as E01, plus training_history.csv)

Run (GPU; one encoder per job)
------------------------------
    python experiments/E04_frozen_geofm/run.py
    # cluster: sbatch --export=ALL,SCRIPT=experiments/E04_frozen_geofm/run.py,EXPERIMENT_REGION=morocco,EXPERIMENT_ENCODER=clay jobs/step_gpu.sbatch
"""
import copy
import importlib.util
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def env_setting(name, default):
    """A setting can be overridden from the job (sbatch --export=EXPERIMENT_<NAME>=...); otherwise the default.
    Input: setting name (e.g. "ENCODER") and default value; output: the value, converted to the default's type.
    This lets one cluster job script run any region / encoder without editing this file."""
    v = os.environ.get(f"EXPERIMENT_{name}")               # e.g. EXPERIMENT_REGION=utah
    if v is None or v == "":
        return default                                      # not set: use the value written below
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")            # "1" / "true" -> True
    return type(default)(v) if default is not None else v  # convert to the type of the default (str, int, float)


# ================================ SETTINGS ================================
# Everything that can be changed for a run. LR / WEIGHT_DECAY / BATCH / EPOCHS / PATIENCE are the training
# settings of the trained head (the encoder is frozen). Early stopping (PATIENCE) ends training once the
# validation macro-F1 has not improved for 8 epochs, which avoids over-fitting the training folds. Three seeds:
# the head starts from random weights, so results vary from run to run; averaging 3 runs reduces this noise.
EXP_DIR = Path(__file__).resolve().parent                  # experiments/E04_frozen_geofm/
ROOT = Path(__file__).resolve().parents[2]                 # project folder
REGION = env_setting("REGION", "morocco")                  # "morocco" (first) | "utah" (later)
ENCODER = env_setting("ENCODER", "clay")                   # "prithvi" | "clay" | "terramind" | "agrifm" | "presto" | "tessera"
LR = 1e-4                                                  # learning rate: step size of each weight update
WEIGHT_DECAY = 1e-4                                        # small pull of the weights towards 0 (regularisation)
BATCH = 8                                                  # tiles per step (x 12 months through the encoder)
EPOCHS, PATIENCE = 50, 8                                   # the maximum: training never runs longer than 50 epochs, even if the model is still improving.
                                                            # PATIENCE = 8 is how long to wait for an improvement before stopping early. After every epoch the script does this:
N_SEEDS = 3                                                # seeds SEED, SEED + 1000, SEED + 2000
SEED = 42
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

# GPU (cuda) on the cluster, Apple GPU (mps) on a Mac, otherwise the CPU. bfloat16 = 16-bit numbers: about half the
# memory and faster on the GPU, with a precision that is sufficient for training a head.
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
AMP = DEVICE == "cuda"                                     # bfloat16 mixed precision on the GPU

if QUICK_TEST:                                             # small, fast version of the whole run
    EPOCHS, PATIENCE, N_SEEDS, WORKERS, BATCH = 2, 1, 1, 0, 2


# =====================================================================================================================
# TILES: the image input of the tile models
# =====================================================================================================================
# The tile store (data_training_prep/03_plan_tiles.py, 04_cut_tiles.py) holds one GeoTIFF per 128 x 128 px tile
# (1.28 km): <tile_id>_img.tif with 12 months x 19 bands. Every labelled pixel of the pixel table knows its tile
# (tile_id) and its position in it (row, col), so the labels can be written into a 128 x 128 target map.
# This part reads a tile, marks months without a clear observation as NaN, builds the target map and stacks tiles
# into batches for the model: x [B, 12, 12, 128, 128], y [B, 128, 128].
def tile_root():
    """Folder of the tile store of the region (tiles/ and tiles_info.json)."""
    return ROOT / "outputs" / REGION / "data_training_prep" / "03_tiles_128px" / "agyear"


class TileTable:
    """The labelled pixels grouped by tile: which rows of the pixel table lie in which tile.
    Input: the pixel table df and the first month of the agricultural year. Holds: groups (tile_id -> array of
    row numbers of df) and meta (per tile: agricultural year and mean lat / lon of its labelled pixels, used as
    the tile's location for the encoders that take a location)."""

    def __init__(self, df, start_month):
        self.df = df
        self.groups = df.groupby("tile_id").indices                      # tile_id -> row numbers of df
        first = df.groupby("tile_id").agg(season=("season", "first"), lat=("lat", "mean"), lon=("lon", "mean"))
        self.meta = first                                                # year and centre (lat, lon) of each tile
        self.start_month = start_month                                   # 9 = the agricultural year starts in September

    def tiles_with(self, folds):
        """Tiles that hold at least one labelled pixel of the given folds (sorted list of tile_ids). Tiles
        without such a pixel would give no loss, so they are not read at all."""
        f = self.df["fold"].to_numpy()
        return sorted(t for t, idx in self.groups.items() if np.isin(f[idx], folds).any())


class TileDataset(torch.utils.data.Dataset):
    """One item = one tile: image x [12 months, 12 bands, 128, 128] (reflectance x 10,000, NaN = no clear
    observation), target [128, 128] (0 irrigated, 1 rainfed, -1 = no label / ignored) and the dates / location.
    Only the labelled pixels of `folds` enter the target: in training the training folds, in validation the
    validation fold, in testing the test fold. All other pixels of the tile are still in the image (context).
    A torch Dataset is a list-like object: len(ds) = number of tiles, ds[i] = the i-th tile; the DataLoader below
    calls ds[i] in parallel worker processes and stacks the results into batches. augment=True (training only)
    turns and mirrors each tile at random, so the model does not learn a fixed orientation of fields."""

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

    def __getitem__(self, i):
        """Item i: (image [12, 12, 128, 128], target [128, 128], meta, i). meta holds the tile centre
        (latlon [2]), the year and day of year of each month (year_doy [12, 2]) and the ISO week of each month
        (week [12]); i is returned so the prediction can be matched back to the tile."""
        tile_id = self.tiles[i]
        # Read the tile as float32 [12 months, 12 S2 bands, 128, 128], reflectance x 10,000, NaN where the month
        # has no clear observation. NaN (rather than 0) lets each encoder decide later how to treat missing months.
        import rasterio
        with rasterio.open(self.dir / f"{tile_id}_img.tif") as src:
            a = src.read()                                               # [12 x 19, 128, 128]
        a = a.reshape(self.n_months, self.n_bands, *a.shape[1:])         # [12 months, 19 bands, 128, 128]
        x = a[:, self.s2_idx].astype(np.float32)                         # [12, 12, 128, 128]
        bad = (a[:, self.nclear_idx] <= 0) | (x == self.nodata).any(1)   # [12, 128, 128] no clear observation
        x[np.broadcast_to(bad[:, None], x.shape)] = np.nan               # -> NaN in every band of that month
        #                                                                  (bad[:, None] repeats the mask per band)
        target = np.full(x.shape[-2:], -1, dtype=np.int64)               # 128 x 128, all "ignore"
        idx = self.table.groups[tile_id]                                 # labelled pixels in this tile ...
        idx = idx[np.isin(self.fold[idx], self.folds)]                   # ... of the allowed folds only
        target[self.rows[idx], self.cols[idx]] = self.labels[idx] - 1    # write their class: 0 irrigated, 1 rainfed
        if self.augment:                                                 # training: random rotation / flip
            k = np.random.randint(4)                                     # 0, 90, 180 or 270 degrees
            x, target = np.rot90(x, k, axes=(2, 3)), np.rot90(target, k) # image and target turned together
            if np.random.rand() < 0.5:                                   # half of the tiles: mirror left-right
                x, target = x[..., ::-1], target[..., ::-1]
        m = self.table.meta.loc[tile_id]
        # Date of each monthly composite = the 15th of each month of the agricultural year, e.g. '2023/24' with
        # start 9 -> 2023-09-15 ... 2024-08-15 (Prithvi, Clay and TESSERA take dates as input).
        # Month mo after the start: (start - 1 + mo) // 12 years later, calendar month (start - 1 + mo) % 12 + 1
        y0, start = int(m["season"][:4]), self.table.start_month
        dates = [pd.Timestamp(y0 + (start - 1 + mo) // 12, (start - 1 + mo) % 12 + 1, 15)
                 for mo in range(self.n_months)]
        meta = {"latlon": np.array([m["lat"], m["lon"]], dtype=np.float32),             # tile centre
                "year_doy": np.array([[d.year, d.dayofyear] for d in dates], dtype=np.float32),   # date of each month
                "week": np.array([d.isocalendar().week for d in dates], dtype=np.float32)}
        # rot90 / flips give "views" with negative strides that torch cannot read; ascontiguousarray makes a copy
        return np.ascontiguousarray(x), np.ascontiguousarray(target), meta, i


def collate(batch):
    """Stack the tiles of a batch: x [B, 12, 12, 128, 128], y [B, 128, 128], meta (dict of [B, ...]).
    The DataLoader calls this to turn a list of B items into tensors with a leading batch dimension B."""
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
    """Reads tiles in WORKERS parallel processes while the GPU trains. Output: an iterable of batches
    (x, y, meta, ids) as made by collate. shuffle=True (training) gives a new random tile order every epoch;
    drop_last skips a last incomplete batch in training; pin_memory speeds up the copy to the GPU."""
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=WORKERS, collate_fn=collate,
                                       drop_last=shuffle and len(ds) > batch, pin_memory=DEVICE == "cuda",
                                       persistent_workers=WORKERS > 0, timeout=LOADER_TIMEOUT if WORKERS > 0 else 0)


# =====================================================================================================================
# BUILDING BLOCKS: L-TAE and the convolution unit
# =====================================================================================================================
# Two small trained parts used by the model below. The L-TAE merges the 12 monthly feature vectors of one place into
# one vector, giving more weight to the informative months (e.g. the dry-season months in which only irrigated
# fields are green). conv_gn is the basic convolution unit of the decoder.
class LTAE(nn.Module):
    """Lightweight temporal attention encoder (Garnot & Landrieu 2020): turns a series of 12 monthly vectors into
    one vector. x [B, T, d_in], mask [B, T] (True = month observed) -> features [B, d_out], attention [B, heads, T].
    Here B = number of patch positions (tiles x n x n), T = 12 months, d_in = width of the encoder's patch
    vector (1,024 for Prithvi / Clay, 768 for TerraMind), d_out = 256.
    Idea: each of the 16 "heads" has one learned query vector; every month gets a score of how well it matches
    the query; the softmax turns the 12 scores into weights that sum to 1; the output is the weighted sum of the
    months. So the model learns which months matter, and months without data can be given weight 0."""

    def __init__(self, d_in, positions, n_head=16, d_k=8, d_model=256, mlp=(256, 128), dropout=0.2, T=1000):
        super().__init__()
        self.n_head, self.d_k = n_head, d_k
        self.inconv = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model))   # d_in -> d_model per month
        # Positional encoding: a fixed sin / cos code of the day of the year (as in transformers), added to each
        # month vector so that the attention knows *when* a month is, not only what it looks like.
        pos = torch.tensor(positions, dtype=torch.float32)[:, None]      # day of the year of each month
        div = torch.pow(T, 2 * (torch.arange(d_model // n_head) // 2) / (d_model // n_head))
        table = pos / div                                                # [12, 16]: one row per month
        table[:, 0::2], table[:, 1::2] = torch.sin(table[:, 0::2]), torch.cos(table[:, 1::2])
        self.register_buffer("pe", table.repeat(1, n_head))              # [T, d_model] sinusoidal "when" code
        self.query = nn.Parameter(torch.randn(n_head, d_k) * d_k ** -0.5)   # one learned question per head
        self.fc_k = nn.Linear(d_model, n_head * d_k)                     # keys: what each month offers
        layers, d = [], d_model
        for h in mlp:                                                    # small MLP after the attention: d -> h
            # Linear = learned matrix multiplication; LayerNorm = rescale to mean 0 / std 1; ReLU = max(0, x)
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)                               # training: random values set to 0
        self.d_out = d                                                   # output width (256 in E04)

    def forward(self, x, mask=None):
        """x [B, 12, d_in] -> (features [B, d_out], attention weights [B, 16 heads, 12])."""
        b, t, _ = x.shape
        h = self.inconv(x) + self.pe[:t]                                 # month vector + its date code [B, 12, 256]
        k = self.fc_k(h).view(b, t, self.n_head, self.d_k)               # keys [B, 12, 16 heads, 8]
        # einsum: for every head, dot product of each month's key with the head's query -> s [B, 16, 12];
        # dividing by sqrt(8) keeps the scores in a range where the softmax is not too peaked
        s = torch.einsum("bthd,hd->bht", k, self.query) / math.sqrt(self.d_k)   # score of each month per head
        if mask is not None:
            s = s.masked_fill(~mask[:, None, :], -1e4)                   # months without data get ~0 weight
        att = torch.softmax(s.float(), dim=-1).to(h.dtype)               # weights over the 12 months (sum 1)
        v = h.view(b, t, self.n_head, -1)                                # each head reads its own channel group
        z = torch.einsum("bht,bthc->bhc", att, v).reshape(b, -1)         # weighted sum of the months
        # v [B, 12, 16, 16] -> per head [B, 16, 16] -> reshape: the 16 heads side by side [B, 256]
        return self.dropout(self.mlp(z)), att


def conv_gn(cin, cout, k=3):
    """Convolution + group normalisation + ReLU (the unit of the decoders).
    [B, cin, H, W] -> [B, cout, H, W] (same size: padding k // 2). A k x k convolution mixes each cell with its
    neighbours; group normalisation rescales the channels in groups (stable with small batches of 8 tiles)."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.GroupNorm(min(16, cout // 4), cout),
                         nn.ReLU(inplace=True))

# =====================================================================================================================
# DECODER: feature pyramid and UPerNet head
# =====================================================================================================================
# The decoder turns feature maps into a class map. It needs the features at several scales (a "pyramid": fine maps
# for field edges, coarse maps for context such as an irrigation scheme), so ViTPyramid / PixelPyramid first make
# four maps of different sizes from one map; UPerHead then merges them into 2 class scores per cell of the finest map.
class UPerHead(nn.Module):
    """UPerNet head (Xiao et al. 2018): pyramid pooling on the coarsest level, FPN top-down path, fusion of all
    levels, 1 x 1 classifier. feats: list of maps from fine to coarse. Pool sizes 1, 2, 4 (instead of 1, 2, 3, 6):
    the coarsest map of a 128 px tile has only 4 x 4 or 8 x 8 cells.
    Input: 4 maps [B, in_chs[i], H_i, W_i] (e.g. Prithvi: 32, 16, 8 and 4 cells per side). Output: class scores
    [B, 2, H_0, W_0] at the size of the finest map (not yet probabilities: softmax is applied later)."""

    def __init__(self, in_chs, ch=128, n_classes=N_CLASSES, pool_scales=(1, 2, 4)):
        super().__init__()
        self.lateral = nn.ModuleList([conv_gn(c, ch, 1) for c in in_chs[:-1]])       # each level -> 128 channels
        # pyramid pooling: the coarsest map averaged to 1 x 1, 2 x 2 and 4 x 4 cells (whole-tile and quarter-tile
        # summaries), so every cell also sees the context of the whole tile
        self.ppm = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s), conv_gn(in_chs[-1], ch, 1)) for s in pool_scales])
        self.bottleneck = conv_gn(in_chs[-1] + len(pool_scales) * ch, ch)           # coarsest map + 3 summaries -> 128
        self.fpn = nn.ModuleList([conv_gn(ch, ch) for _ in in_chs[:-1]])           # 3 x 3 smoothing per level
        self.fuse = conv_gn(len(in_chs) * ch, ch)                                   # 4 levels x 128 -> 128
        self.cls = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(ch, n_classes, 1))    # 128 -> 2 class scores

    def forward(self, feats):
        """feats: 4 maps from fine to coarse -> class scores [B, 2, H_0, W_0]."""
        top = feats[-1]                                                  # coarsest map
        # each summary is stretched back (bilinear interpolation) to the size of the coarsest map, then stacked
        pooled = [F.interpolate(p(top), size=top.shape[-2:], mode="bilinear", align_corners=False) for p in self.ppm]
        # lat: the 3 finer maps brought to 128 channels + the coarsest map merged with its summaries (4 maps, 128 ch)
        lat = [l(f) for l, f in zip(self.lateral, feats[:-1])] + [self.bottleneck(torch.cat([top] + pooled, 1))]
        for i in range(len(lat) - 1, 0, -1):                             # top-down: coarse context added to finer maps
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[-2:], mode="bilinear", align_corners=False)
        outs = [f(l) for f, l in zip(self.fpn, lat[:-1])] + [lat[-1]]
        size = outs[0].shape[-2:]                                        # size of the finest map
        # all 4 maps upsampled to the finest size, stacked [B, 4 x 128, H_0, W_0], mixed to 128, then 1 x 1 conv -> 2
        outs = [o if o.shape[-2:] == size else F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs]
        return self.cls(self.fuse(torch.cat(outs, 1)))                   # all levels stacked, mixed, classified


class ViTPyramid(nn.Module):
    """Single-scale patch features -> 4 scales (x4, x2, x1, x0.5), as for plain ViTs in PANGAEA / ViTDet.
    For 16 px patches: 8 x 8 -> 32 x 32 (40 m), 16 x 16, 8 x 8, 4 x 4 cells.
    For Clay (8 px patches): 16 x 16 -> 64 x 64 (20 m), 32 x 32, 16 x 16, 8 x 8 cells.
    Needed because a ViT (vision transformer: an image model that cuts the image into patches and compares every
    patch with every other) gives one map of one size, while UPerNet expects four. Input [B, cin = 256, n, n]
    (the L-TAE output), output 4 maps of ch = 128 channels."""

    def __init__(self, cin, ch):
        super().__init__()
        # ConvTranspose2d(k=2, stride=2) = learned upsampling that doubles the height and width; twice -> x4
        self.up4 = nn.Sequential(nn.ConvTranspose2d(cin, ch, 2, 2), nn.GroupNorm(16, ch), nn.GELU(), nn.ConvTranspose2d(ch, ch, 2, 2))
        self.up2 = nn.ConvTranspose2d(cin, ch, 2, 2)                     # x2
        self.same = nn.Conv2d(cin, ch, 1)                                # x1 (only 256 -> 128 channels)
        self.down = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(cin, ch, 1))   # x0.5: maximum of each 2 x 2 block

    def forward(self, x):
        """[B, 256, n, n] -> [[B, 128, 4n, 4n], [B, 128, 2n, 2n], [B, 128, n, n], [B, 128, n/2, n/2]]."""
        return [self.up4(x), self.up2(x), self.same(x), self.down(x)]


class PixelPyramid(nn.Module):
    """10 m pixel features -> 4 scales (x1, x1/2, x1/4, x1/8) by average pooling, for the UPerNet head.
    [B, 128, 128, 128] -> maps of 128, 64, 32 and 16 cells per side (10, 20, 40, 80 m), 128 channels each.
    No trained weights: the coarser maps are plain averages of 2 x 2, 4 x 4 and 8 x 8 pixels."""

    def forward(self, x):
        """x [B, C, H, W] -> [x, mean over 2 x 2, 4 x 4, 8 x 8 blocks]."""
        return [x] + [F.avg_pool2d(x, k) for k in (2, 4, 8)]

# =====================================================================================================================
# ENCODERS: the six foundation models
# =====================================================================================================================
# Loading the six pretrained encoders and the details each one needs: which Sentinel-2 bands in which order, which
# normalisation (mean / std the model was pretrained with), patch size or per-pixel input, and dates / location.
# Image models (Prithvi, Clay, TerraMind, AgriFM) are described by a small "spec" class (bands, statistics,
# patch size, load_encoder); the model class further below calls them. Pixel models (Presto, TESSERA) are wrapped
# as nn.Modules that take [N pixels, 12 months, 12 bands] and return one 128-d vector per pixel.
# All encoders are used with their pretrained weights unchanged (frozen); they only produce features.
PRESTO_REPO = ROOT / "external" / "presto"
PRESTO_URL = "https://github.com/nasaharvest/presto"
PRESTO_WEIGHTS = ROOT / "checkpoints" / "presto" / "default_model.pt"
TESSERA_REPO = ROOT / "external" / "tessera"
TESSERA_URL = "https://github.com/ucam-eo/tessera"
TESSERA_HF = ("geotessera/TESSERA-V-2.0-2B-M", "ckpt/student_medium.pt")
TESSERA_WEIGHTS = ROOT / "checkpoints" / "tessera" / "ckpt" / "student_medium.pt"
CHUNK = 16384                     # pixels per encoder call (one 128 px tile = 128 x 128); limits GPU memory


def _clone(url, path):
    """git clone a model's code into external/ (first use only)."""
    if not path.exists():
        print(f"Cloning {url} -> {path}")
        subprocess.run(["git", "clone", "--depth", "1", url, str(path)], check=True)


def _import(path, name):
    """Import one .py file of a cloned repository as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _download(url, path):
    """Download url to path (via a .part file, so a broken download is redone)."""
    import urllib.request
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def _hf_cache(folder):
    """Hugging Face downloads go to checkpoints/<model>/ instead of the hidden cache (set before TerraTorch loads)."""
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(folder)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(folder)


class Prithvi:
    """Prithvi-EO-2.0-300M-TL (Szwarcman et al. 2024); model card bands HLS B02-B07 = Sentinel-2 B2 B3 B4 B8A B11 B12.
    MEAN / STD: the pretraining statistics (reflectance x 10,000).
    Input: 6 bands, standardised as (x - MEAN) / STD, as clips of 4 months [B, 6, 4, 128, 128], with the date of
    each month (year, day of year) and the tile centre (lat, lon) ("TL" = temporal + location version).
    The image is cut into 16 x 16 px patches: 8 x 8 = 64 patches per month, 256 per 4-month clip.
    Output per clip: one 1,024-d vector per patch and month; after 3 clips -> [B, 12 months, 1,024, 8, 8].
    To a map: L-TAE over the months at each of the 8 x 8 positions -> ViTPyramid -> UPerNet -> 32 x 32 cells
    (40 m) -> bilinear to 128 x 128 px (see GeoFMSegmenter.forward)."""
    S2_NAMES = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    MEAN = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], dtype=np.float32)
    STD = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], dtype=np.float32)
    PATCH_PX, DIM, FRAMES_PER_PASS, USE_COORDS = 16, 1024, 4, True   # 16 px patches, 1,024-d tokens, 4 months per pass
    WEIGHTS_DIR = ROOT / "checkpoints" / "prithvi"

    @classmethod
    def load_encoder(cls):
        """The pretrained Prithvi encoder from TerraTorch (weights downloaded from Hugging Face on first use),
        set up for clips of 4 frames. .eval() = inference mode (no dropout)."""
        _hf_cache(cls.WEIGHTS_DIR)
        from terratorch.registry import BACKBONE_REGISTRY
        return BACKBONE_REGISTRY.build("prithvi_eo_v2_300_tl", pretrained=True,
                                       num_frames=cls.FRAMES_PER_PASS).eval()


class Clay:
    """Clay v1.5 (Clay Foundation 2024); band means / stds and wavelengths from Clay's metadata.yaml (sentinel-2-l2a).
    Input: 10 bands (no B1, B9), standardised with these means / stds, one month at a time [B x 12, 10, 128, 128],
    plus the week of the year, the time of day, the location, the pixel size (10 m) and the band wavelengths
    (Clay is built to accept any sensor, so it is told which wavelengths it sees).
    Patches of 8 x 8 px: 16 x 16 = 256 patches per month. Output: one 1,024-d vector per patch and month,
    arranged as [B, 12, 1,024, 16, 16]. To a map: L-TAE per patch position -> ViTPyramid -> UPerNet ->
    64 x 64 cells (20 m) -> bilinear to 128 x 128 px."""
    BANDS = [("B2", 1105.0, 1809.0, 0.493), ("B3", 1355.0, 1757.0, 0.560), ("B4", 1552.0, 1888.0, 0.665),
             ("B5", 1887.0, 1870.0, 0.704), ("B6", 2422.0, 1732.0, 0.740), ("B7", 2630.0, 1697.0, 0.783),
             ("B8", 2743.0, 1742.0, 0.842), ("B8A", 2785.0, 1648.0, 0.865), ("B11", 2388.0, 1470.0, 1.610),
             ("B12", 1835.0, 1379.0, 2.190)]                             # (band, mean, std, wavelength in um)
    S2_NAMES = [b[0] for b in BANDS]
    MEAN = np.array([b[1] for b in BANDS], dtype=np.float32)
    STD = np.array([b[2] for b in BANDS], dtype=np.float32)
    WAVES = [b[3] for b in BANDS]
    PATCH_PX, DIM, GSD_M = 8, 1024, 10.0
    CHECKPOINT = ROOT / "checkpoints" / "clay" / "clay-v1.5.ckpt"
    METADATA = ROOT / "checkpoints" / "clay" / "metadata.yaml"
    CHECKPOINT_URL = "https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt"
    METADATA_URL = "https://raw.githubusercontent.com/Clay-foundation/model/main/configs/metadata.yaml"

    @classmethod
    def load_encoder(cls):
        """Clay encoder; mask_ratio = 0 and shuffle = False keep every patch, in grid order.
        (In pretraining Clay hides a share of the patches and learns to reconstruct them; here nothing is hidden.)
        Only the encoder part of the pretrained model is returned; the reconstruction decoder is not used."""
        if not cls.CHECKPOINT.exists():
            _download(cls.CHECKPOINT_URL, cls.CHECKPOINT)
        if not cls.METADATA.exists():
            _download(cls.METADATA_URL, cls.METADATA)
        from claymodel.module import ClayMAEModule
        module = ClayMAEModule.load_from_checkpoint(str(cls.CHECKPOINT), metadata_path=str(cls.METADATA),
                                                    mask_ratio=0.0, shuffle=False)
        return module.model.encoder.eval()


class TerraMind:
    """TerraMind-1.0-base (Jakubik et al. 2025), Sentinel-2 L2A only; pretraining statistics of TerraTorch's
    terramind_register.py (untok_sen2l2a@224).
    Input: all 12 bands, standardised with these statistics, one month at a time [B x 12, 12, 128, 128]; no dates
    or location. Patches of 16 x 16 px: 8 x 8 = 64 per month. Output: one 768-d vector per patch and month,
    arranged as [B, 12, 768, 8, 8]. To a map: as Prithvi (L-TAE -> ViTPyramid -> UPerNet -> 32 x 32 cells, 40 m
    -> bilinear to 128 x 128 px). TerraMind can take several modalities (e.g. Sentinel-1, land cover); only
    Sentinel-2 L2A is given here (D14: Sentinel-2 only for every input)."""
    S2_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    MEAN = np.array([1390.458, 1503.317, 1718.197, 1853.91, 2199.1, 2779.975, 2987.011, 3083.234, 3132.22,
                     3162.988, 2424.884, 1857.648], dtype=np.float32)
    STD = np.array([2106.761, 2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829,
                    1797.379, 1434.261, 1334.311], dtype=np.float32)
    PATCH_PX, DIM = 16, 768
    WEIGHTS_DIR = ROOT / "checkpoints" / "terramind"

    @classmethod
    def load_encoder(cls):
        """The pretrained TerraMind encoder from TerraTorch with the S2L2A input only; merge_method="mean" averages
        the tokens of the given modalities per patch (with one modality: the S2 tokens themselves)."""
        _hf_cache(cls.WEIGHTS_DIR)
        from terratorch.registry import BACKBONE_REGISTRY
        return BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=True, modalities=["S2L2A"],
                                       merge_method="mean").eval()


class AgriFM:
    """AgriFM (Li et al. 2025): the Sentinel-2 encoder of the repository's configs/cropland_mapping.py
    (PretrainingSwinTransformer3DEncoder) with the AgriFM.pth weights. Normalised with the region's band
    statistics (computed in GeoFMSegmenter.__init__), not fixed pretraining statistics (D15: AgriFM normalised
    with the per-band mean / std of the region's own imagery, because the pretraining statistics are not
    documented and the example config's statistics do not fit cloud-masked monthly composites; see
    docs/decisions.md).
    Input: 10 bands, all 12 months in one pass [B, 12, 10, 128, 128]. AgriFM is a video Swin transformer: its
    patches are small 3-D blocks of 4 months x 4 x 4 px, so it mixes time and space inside the encoder itself.
    Output: a list of 4 feature maps of decreasing size (a ready-made pyramid; the time axis is already merged),
    which go straight into UPerNet (no L-TAE, no ViTPyramid) -> bilinear to 128 x 128 px."""
    S2_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    PATCH_SIZE = (4, 4, 4)            # (months, pixels, pixels) of the pretrained patch embedding
    REPO = ROOT / "external" / "AgriFM"
    REPO_URL = "https://github.com/flyakon/AgriFM"
    WEIGHTS = ROOT / "checkpoints" / "agrifm" / "AgriFM.pth"
    WEIGHTS_URL = "https://glass.hku.hk/casual/AgriFM/AgriFM.pth"

    @classmethod
    def load_encoder(cls):
        """Build AgriFM's encoder with the settings of its cropland_mapping config and load the pretrained
        weights. Swin settings: 128-d patch vectors, 4 stages with 2, 2, 18, 2 blocks; out_indices (0, 1, 2, 3)
        return the output of all 4 stages, which become the 4 pyramid levels for UPerNet."""
        try:
            import mmengine  # noqa: F401
        except ImportError:
            raise SystemExit("AgriFM needs the mmengine package -> pip install mmengine")
        _clone(cls.REPO_URL, cls.REPO)
        if not cls.WEIGHTS.exists():
            _download(cls.WEIGHTS_URL, cls.WEIGHTS)
        # The encoder class: AgriFM's video_swin_transformer.py loaded on its own; its two mmseg registries are
        # replaced by plain mmengine registries, so no mmcv / mmseg install is needed.
        import types
        from mmengine.registry import Registry
        registry = Registry("agrifm")
        # AgriFM's file imports names from the mmseg package; empty stand-in modules with these names are put in
        # sys.modules so the import succeeds, and they point to the mmengine registry created above
        for name in ["mmseg", "mmseg.models", "mmseg.models.builder", "mmseg.registry", "mmseg.registry.registry"]:
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["mmseg.models.builder"].BACKBONES = registry
        sys.modules["mmseg.registry.registry"].MODELS = registry
        sys.modules["mmseg.registry.registry"].TRANSFORMS = Registry("agrifm_transforms")
        encoder_class = _import(cls.REPO / "AgriFM" / "models" / "video_swin_transformer.py",
                                "agrifm_video_swin").PretrainingSwinTransformer3DEncoder
        # settings as in AgriFM's cropland_mapping config; each stage outputs a 2-D map (time merged in the encoder)
        encoder = encoder_class(
            patch_emd_cfg=dict(type="SwinPatchEmbed3D", patch_size=cls.PATCH_SIZE, in_chans=10, embed_dim=128),
            backbone_cfg=dict(type="SwinTransformer3D", pretrained=None, pretrained2d=False, patch_size=cls.PATCH_SIZE,
                              embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], window_size=(8, 7, 7),
                              out_indices=(0, 1, 2, 3), mlp_ratio=4.0, qkv_bias=True, qk_scale=None, drop_rate=0.0,
                              attn_drop_rate=0.0, drop_path_rate=0.0, patch_norm=False, frozen_stages=-1,
                              use_checkpoint=False, downsample_steps=((2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)),
                              feature_fusion="cat", mean_frame_down=True),
            init_cfg=None)
        # Checkpoint names: "encoder.backbone.*" -> "backbone.*", "encoder.S2_patch_emd.weights/bias" ->
        # "patch_emd.proj.weight/bias". Stops if any encoder weight is missing or has another shape.
        state = torch.load(cls.WEIGHTS, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        renamed = {"encoder.S2_patch_emd.weights": "patch_emd.proj.weight",
                   "encoder.S2_patch_emd.bias": "patch_emd.proj.bias"}
        source = {renamed.get(k, k.removeprefix("encoder.")): v for k, v in state.items()
                  if k in renamed or k.startswith("encoder.backbone.")}
        own = encoder.state_dict()                        # the weights the freshly built encoder expects
        # relative_position_index is a fixed lookup table that the model computes itself, not a learned weight
        bad = [k for k, v in own.items() if (k not in source or source[k].shape != v.shape)
               and not k.endswith("relative_position_index")]
        if bad:
            raise SystemExit(f"AgriFM weights: {len(bad)} encoder tensors missing or of another shape, e.g. {bad[:3]}")
        encoder.load_state_dict({k: v for k, v in source.items() if k in own}, strict=False)
        return encoder.eval()


IMAGE_ENCODERS = {"prithvi": Prithvi, "clay": Clay, "terramind": TerraMind, "agrifm": AgriFM}


class PrestoEncoder(nn.Module):
    """Presto (Tseng et al. 2023; github.com/nasaharvest/presto, MIT licence): s2 [N, T, 12] (S2_BANDS order,
    reflectance x 10,000, NaN = missing) -> [N, 128]. Input per month: 17 channels in Presto's groups (S1, S2,
    ERA5, SRTM, NDVI); Sentinel-2 only (D14: Sentinel-2 only for every input, Sentinel-1 only as an optional
    ablation): the S1, ERA5 and SRTM groups and Dynamic World are masked. Presto
    needs the same tokens masked for every pixel of a batch, so missing months are filled by linear interpolation
    in time instead of being masked. Output: mean of the encoder tokens.
    Presto is a pixel time-series model: it sees one pixel's 12-month series at a time (no neighbours), with
    10 S2 bands as reflectance 0-1 and NDVI = (B8 - B4) / (B8 + B4), the tile centre and the first month.
    To a map: the [N = B x 128 x 128, 128] vectors are put back on the tile grid [B, 128, 128, 128 px] ->
    PixelPyramid (4 scales) -> UPerNet -> 128 x 128 class scores (no L-TAE: Presto has already merged the months)."""
    S2_IN = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]       # Presto channels 2-11
    dim = 128

    def __init__(self):
        super().__init__()
        _clone(PRESTO_URL, PRESTO_REPO)
        presto = _import(PRESTO_REPO / "single_file_presto.py", "single_file_presto")
        model = presto.Presto.construct()
        if not PRESTO_WEIGHTS.exists():
            PRESTO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            PRESTO_WEIGHTS.write_bytes((PRESTO_REPO / "data" / "default_model.pt").read_bytes())
        model.load_state_dict(torch.load(PRESTO_WEIGHTS, map_location="cpu"))
        self.encoder = model.encoder                      # only the encoder; Presto's reconstruction decoder is unused
        self.s2_idx = [S2_BANDS.index(b) for b in self.S2_IN]   # positions of Presto's 10 bands in the tile's 12
        mask = torch.ones(17)                             # Presto's convention: 1 = channel hidden, 0 = channel given
        mask[2:12] = 0                                    # keep S2 (2-11) and NDVI (16); mask S1, ERA5, SRTM
        mask[16] = 0
        self.register_buffer("band_mask", mask)

    def _encode(self, s2, valid, latlon, month):
        """One chunk: s2 [n, 12, 12], valid [n, 12], latlon [n, 2], first month (0 = January) -> [n, 128]."""
        n, t, _ = s2.shape
        # Gap filling: linear interpolation over the months where valid [n, 12] is False; the first / last months
        # take the nearest observed month; pixels never observed -> 0 (Presto input).
        # Example (one band, months 1-5): [0.2, NaN, NaN, 0.5, NaN] -> [0.2, 0.3, 0.4, 0.5, 0.5].
        # Done for all pixels at once, without a Python loop over pixels.
        a = s2[:, :, self.s2_idx]                                           # Presto's 10 bands [n, 12, 10]
        steps = torch.arange(t, device=a.device).expand(n, t)               # [n, T]: 0, 1, ..., 11 in every row
        # prev: index of the last observed month at or before each month (-1 = none). cummax = running maximum.
        prev = torch.cummax(torch.where(valid, steps, torch.full_like(steps, -1)), dim=1).values
        # nxt: index of the next observed month at or after each month (t = none); same trick run backwards in time
        nxt = torch.flip(torch.cummin(torch.flip(torch.where(valid, steps, torch.full_like(steps, t)), [1]),
                                      dim=1).values, [1])
        a0 = torch.nan_to_num(a)                                            # NaN -> 0 (replaced below where missing)
        pv = torch.gather(a0, 1, prev.clamp(0, t - 1)[..., None].expand_as(a0))   # values of the previous observation
        nv = torch.gather(a0, 1, nxt.clamp(0, t - 1)[..., None].expand_as(a0))    # values of the next observation
        hp, hn = (prev >= 0)[..., None], (nxt < t)[..., None]               # does a previous / next observation exist
        w = ((steps - prev) / (nxt - prev).clamp(min=1))[..., None].to(a.dtype)   # 0 at prev ... 1 at nxt
        # both sides observed: interpolate; only one side: copy it; neither: 0
        filled = torch.where(hp & hn, pv + (nv - pv) * w,
                             torch.where(hp, pv, torch.where(hn, nv, torch.zeros_like(pv))))
        x = torch.where(valid[..., None], a0, filled) / 10000.0             # gap-filled reflectance 0-1
        b4, b8 = x[:, :, 2], x[:, :, 6]                                 # red and NIR in Presto's band order
        ndvi = ((b8 - b4) / (b8 + b4).clamp(min=1e-6)).clamp(-1, 1)     # clamp avoids division by 0
        full = torch.zeros(n, t, 17, device=s2.device, dtype=x.dtype)   # [n, 12, 17]: all of Presto's channels
        full[:, :, 2:12] = x
        full[:, :, 16] = ndvi
        dw = torch.full((n, t), 9, dtype=torch.long, device=s2.device)          # 9 = no Dynamic World class
        mask = self.band_mask.expand(n, t, 17)                          # the same channel mask for every pixel
        # month = calendar month of the first time step; Presto derives the month of every step from it
        return self.encoder(full, dw, latlon, mask=mask, month=month, eval_task=True)

    def forward(self, s2, valid, latlon, start_month, doys):
        """s2 [N, 12, 12] raw reflectance with NaN, valid [N, 12], latlon [N, 2] -> features [N, 128].
        N can be 8 tiles x 16,384 pixels, so the pixels are encoded one chunk (tile) at a time.
        checkpoint (recompute instead of storing intermediate values) is only used if the encoder were trained;
        in E04 the encoder is frozen, so the plain call is taken. doys is not used by Presto."""
        month = int(start_month) - 1                                            # 0 = January
        outs = []
        for s in range(0, len(s2), CHUNK):                                      # 16,384 pixels (one tile) at a time
            args = (s2[s:s + CHUNK], valid[s:s + CHUNK], latlon[s:s + CHUNK])
            if torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters()):
                outs.append(checkpoint(lambda a, b, c: self._encode(a, b, c, month), *args, use_reentrant=False))
            else:
                outs.append(self._encode(*args, month))
        return torch.cat(outs)


# ---- observation-count bins and padding, as in tessera_infer_v2/student/infer.py (pad_to_bin of training)
BIN_EDGES = list(range(8, 257, 8))


class TesseraEncoder(nn.Module):
    """TESSERA v2 Medium pixel student (Feng et al. 2025; github.com/ucam-eo/tessera, code MIT, weights CC0):
    s2 [N, T, 12] (S2_BANDS order, reflectance x 10,000, NaN = missing) -> [N, 128]. Input: the clear months of a
    pixel as a set of (10 bands z-scored with the model's statistics, day of year); each observation is one
    monthly composite dated the 15th. As in the reference inference code, the observations are padded or
    subsampled to the size bin of their count (8 or 16 for 12 months). Sentinel-2 only (D14: Sentinel-2 only for
    every input): the Sentinel-1 branch gets one empty observation.
    Like Presto, TESSERA is a pixel time-series model (one pixel at a time, no neighbours). Unlike Presto it is
    given only the clear months (no gap filling), each with its day of year. Its output vector [N, 128] goes the
    same way to a map: back on the tile grid -> PixelPyramid -> UPerNet -> 128 x 128 class scores.
    Example: a pixel with 10 clear months falls in the 16-slot bin; its 10 months fill slots 1-10 and 6 of them
    are repeated to fill slots 11-16 (see the slot pattern in _encode)."""
    S2_IN = ["B4", "B2", "B3", "B8", "B8A", "B5", "B6", "B7", "B11", "B12"]   # TESSERA's band order
    dim = 128

    def __init__(self):
        super().__init__()
        _clone(TESSERA_URL, TESSERA_REPO)
        if not TESSERA_WEIGHTS.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download(TESSERA_HF[0], TESSERA_HF[1], local_dir=str(TESSERA_WEIGHTS.parents[1]))
        student = TESSERA_REPO / "tessera_infer_v2" / "student"
        tm = _import(student / "model.py", "tessera_student_model")
        self.model = tm.load_model(str(TESSERA_WEIGHTS), torch.device("cpu"))
        self.s2_idx = [S2_BANDS.index(b) for b in self.S2_IN]
        self.register_buffer("mean", torch.tensor(tm.S2_BAND_MEAN))
        self.register_buffer("std", torch.tensor(tm.S2_BAND_STD))
        # PyTorch's fast inference path of nn.TransformerEncoderLayer reads the weights directly and would skip LoRA
        # adapters on linear1 / linear2; it is switched off (same results without adapters).
        torch.backends.mha.set_fastpath_enabled(False)

    def _encode(self, s2, valid, doys):
        """One chunk of pixels: s2 [n, 12, 12], valid [n, 12], doys [12] -> [n, 128]. The pixels are split into
        groups with the same observation-count bin, because a group must have the same number of slots."""
        n, t, _ = s2.shape
        # z-score with TESSERA's own statistics; NaN -> 0 first (those months are never selected below)
        x = (torch.nan_to_num(s2[:, :, self.s2_idx]) - self.mean) / (self.std + 1e-9)
        v = valid.cpu().numpy()
        # Number of slots per pixel: the smallest multiple of 8 that holds its clear months (1-8 -> 8, 9-16 -> 16),
        # 0 for a pixel without any clear month. n_obs [n] -> bins [n].
        n_obs = v.sum(1)
        bins = np.full_like(n_obs, BIN_EDGES[-1])
        bins[n_obs <= 0] = 0
        for edge in reversed(BIN_EDGES):
            bins = np.where((n_obs > 0) & (n_obs <= edge), edge, bins)
        out = torch.zeros(n, self.dim, device=s2.device, dtype=x.dtype)
        for b in np.unique(bins):
            rows = np.flatnonzero(bins == b)
            if b == 0:
                continue                                           # never observed: zero vector
            # src [G, b]: month index per slot = the clear months of each pixel, padded / subsampled to the bin
            # size. argsort of ~valid (False before True), stable: the clear months first, in time order, then
            # the others
            size, vg = int(b), v[rows]
            sorted_pos = np.argsort(~vg, axis=1, kind="stable")
            n_per = vg.sum(1)
            src = np.zeros((len(vg), size), dtype=np.int64)
            for cnt in np.unique(n_per):
                sel = np.flatnonzero(n_per == cnt)
                # which of the n = cnt clear months fill the `size` slots. More months than slots: an evenly spaced
                # subset. Fewer: all n, then extra copies (the middle month of `remain` equal groups, or a repeated
                # cycle if more copies than n are needed). Example: n = 5, size = 8 -> [0, 1, 2, 3, 4, 1, 3, 4].
                n_clear = int(cnt)
                if n_clear >= size:
                    pattern = np.linspace(0, n_clear - 1, size, dtype=np.int64)
                else:
                    remain = size - n_clear
                    if remain <= n_clear:
                        fill = np.array([g[len(g) // 2] for g in np.array_split(np.arange(n_clear), remain)], dtype=np.int64)
                    else:
                        fill = (np.arange(remain) % n_clear).astype(np.int64)
                    pattern = np.concatenate([np.arange(n_clear, dtype=np.int64), fill])
                src[sel] = sorted_pos[sel][:, pattern]
            src_t = torch.from_numpy(src).to(s2.device)
            r = torch.from_numpy(rows).to(s2.device)
            # gather: pick for every slot the bands of its month -> g [G pixels, b slots, 10 bands]
            g = torch.gather(x[r], 1, src_t[..., None].expand(-1, -1, x.shape[2]))
            d = doys.to(s2.device)[src_t].to(x.dtype)               # day of year of each slot [G, b]
            s2_in = torch.cat([g, d[..., None]], -1)               # bands + day of year per observation
            s1_in = torch.zeros(len(rows), 1, 3, device=s2.device, dtype=x.dtype)      # no Sentinel-1 (D14)
            out[r] = self.model.encode(s2_in, s1_in).to(out.dtype)
        return out

    def forward(self, s2, valid, latlon, start_month, doys):
        """s2 [N, 12, 12], valid [N, 12], doys [12] -> [N, 128], one chunk (tile) at a time as for Presto.
        latlon and start_month are accepted for the same call signature as Presto but not used."""
        outs = []
        for s in range(0, len(s2), CHUNK):
            args = (s2[s:s + CHUNK], valid[s:s + CHUNK])
            if torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters()):
                outs.append(checkpoint(lambda a, b: self._encode(a, b, doys), *args, use_reentrant=False))
            else:
                outs.append(self._encode(*args, doys))
        return torch.cat(outs)


PIXEL_ENCODERS = {"presto": PrestoEncoder, "tessera": TesseraEncoder}

_ENCODERS = {}                                                   # encoder loaded once per process


# =====================================================================================================================
# MODEL: frozen encoder + temporal head + decoder
# =====================================================================================================================
# The full model: it takes a batch of tiles [B, 12 months, 12 bands, 128, 128] and returns class scores
# [B, 2, 128, 128]. Three routes, depending on the encoder:
#   Prithvi / Clay / TerraMind: patch vectors per month -> L-TAE per patch position -> ViTPyramid -> UPerNet
#   AgriFM: its own 4-level pyramid (months already merged) -> UPerNet
#   Presto / TESSERA: one vector per pixel (months already merged) -> PixelPyramid -> UPerNet
# Only the parts after the encoder have trainable weights; the training loop below updates only those.
class GeoFMSegmenter(nn.Module):
    """Frozen foundation-model encoder + L-TAE over the months + pyramid + UPerNet -> class scores [B, 2, H, W].
    nn.Module is PyTorch's base class for a model: __init__ creates the layers (and their weights), forward
    describes how the data flows through them; model(x, meta) calls forward."""

    def __init__(self, name, ltae_dim=256, decoder_ch=128):
        """name: encoder name; ltae_dim: width of the L-TAE output (256); decoder_ch: channels of the
        pyramid / UPerNet maps (128). Builds the frozen encoder copy and the new, randomly initialised head."""
        super().__init__()
        self.name = name
        self.start_month = json.loads((tile_root() / "tiles_info.json").read_text())["start_month"]
        # The pretrained encoder (spec, encoder) is loaded once per process (in _ENCODERS); every model gets its own
        # deep copy. Loading takes time (and downloads on first use), while a new model is built for every round
        # and seed (5 x 3 = 15 times); the copy guarantees that each model starts from the untouched pretrained
        # weights. spec (mod) is the image-model class (Prithvi, Clay, ...) or None for the pixel models.
        if name not in _ENCODERS:
            if name in PIXEL_ENCODERS:
                _ENCODERS[name] = (None, PIXEL_ENCODERS[name]().cpu())
            else:
                spec = IMAGE_ENCODERS[name]
                _ENCODERS[name] = (spec, spec.load_encoder().cpu())
        mod, self.encoder = _ENCODERS[name][0], copy.deepcopy(_ENCODERS[name][1])   # a copy of the pretrained encoder
        self.mod = mod
        for p in self.encoder.parameters():
            # requires_grad = False: PyTorch computes no gradients for these weights, so they are never updated
            p.requires_grad = False                                      # frozen: the encoder never learns
        self.frozen = True
        if name in PIXEL_ENCODERS:                     # Presto / TESSERA: raw reflectance in, per-pixel features out
            self.pyramid = PixelPyramid()
            self.head = UPerHead([self.encoder.dim] * 4, decoder_ch)    # 4 levels of 128 channels each
            return
        self.bands = [S2_BANDS.index(b) for b in mod.S2_NAMES]          # the bands this encoder was pretrained on
        if name == "agrifm":
            # Region band statistics for AgriFM (D15: region statistics instead of the config's): per-band mean / std
            # of the region's tile store (valid pixels, every 4th pixel of 200 random tiles; imagery only, no
            # labels), in reflectance x 10,000. Uses the running sums of x and x^2:
            # std = sqrt(mean(x^2) - mean(x)^2), so the tiles never need to be in memory together.
            import rasterio
            info = json.loads((tile_root() / "tiles_info.json").read_text())
            mb = info["month_bands"]
            files = sorted((tile_root() / "tiles").glob("*_img.tif"))
            files = [files[i] for i in np.random.default_rng(0).choice(len(files), min(200, len(files)), replace=False)]
            idx = [mb.index(b) for b in mod.S2_NAMES]
            total, total_sq, count = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))
            for f in files:
                with rasterio.open(f) as src:
                    a = src.read()[:, ::4, ::4].reshape(info["n_months"], len(mb), -1)   # [12, 19, 32 x 32 pixels]
                clear = a[:, mb.index("S2_NCLEAR")] > 0                   # [12, 1,024] month has a clear scene
                v = a[:, idx].astype(np.float64)
                ok = clear[:, None] & (v != info["nodata"])
                total += np.where(ok, v, 0).sum((0, 2))                 # sum over months and pixels, per band
                total_sq += np.where(ok, v ** 2, 0).sum((0, 2))
                count += ok.sum((0, 2))
            mean = total / count
            std = np.sqrt(total_sq / count - mean ** 2)
        else:
            mean, std = mod.MEAN, mod.STD                                # pretraining statistics
        # register_buffer: stored with the model and moved to the GPU with it, but not trained.
        # Shape [1, 1, bands, 1, 1] so that it broadcasts over [B, 12 months, bands, 128, 128]
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, -1, 1, 1))
        if name == "agrifm":                                             # AgriFM gives its own multi-scale maps
            # one dummy pass with an empty tile, only to read how many channels each of AgriFM's 4 maps has
            with torch.no_grad():
                feats = self.encoder(torch.zeros(1, 12, len(self.bands), 128, 128))["features_list"]
            chans = [f.shape[1] for f in sorted(feats, key=lambda f: -f.shape[-1])]
            self.head = UPerHead(chans, decoder_ch)
        else:                                                            # Prithvi, Clay, TerraMind
            self.patch = mod.PATCH_PX
            # L-TAE: [patch positions, 12 months, DIM] -> [patch positions, 256] (mlp=(256,): one layer after it).
            # Time code of the L-TAE = day of the agricultural year at the middle of each month (30.44 = mean month
            # length in days): [15, 45, 75, ..., 349]
            positions = [int(15 + 30.44 * m) for m in range(12)]
            self.ltae = LTAE(mod.DIM, positions, n_head=16, d_k=8, d_model=256, mlp=(ltae_dim,), dropout=0.1)
            self.pyramid = ViTPyramid(ltae_dim, decoder_ch)
            self.head = UPerHead([decoder_ch] * 4, decoder_ch)

    def train(self, mode=True):
        """model.train() switches every layer to training behaviour (dropout on, normalisation statistics updated);
        model.eval() switches it off. Here the encoder is always kept in eval mode, so the frozen encoder gives
        exactly the features it was pretrained to give, also while the head is trained."""
        super().train(mode)
        if self.frozen:
            self.encoder.eval()                       # frozen encoder: no dropout / norm statistics updates
        return self

    def forward(self, x, meta):
        """x [B, 12, 12, 128, 128] (reflectance x 10,000, NaN = missing), meta -> class scores [B, 2, 128, 128].
        torch.set_grad_enabled(False) around the encoder: no gradients are kept for the frozen part, which saves
        a large amount of GPU memory; the head after it is still trained normally."""
        if self.name in PIXEL_ENCODERS:
            with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
                # Presto / TESSERA: x [B, T, 12, H, W] raw reflectance with NaN -> pixel features [B, 128, H, W].
                # The pixel models do their own scaling and handle missing months themselves, so they get the raw
                # values.
                b, t, c, h, w = x.shape
                valid = ~torch.isnan(x).any(2)                                   # [B, 12, 128, 128] month observed
                px = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)           # one 12-month series per pixel
                # px: [B, 12, 12, 128, 128] -> [B, 128, 128, 12, 12] -> [B x 16,384 pixels, 12 months, 12 bands]
                pv = valid.permute(0, 2, 3, 1).reshape(b * h * w, t)             # [B x 16,384, 12]
                latlon = meta["latlon"].to(x.device).repeat_interleave(h * w, 0) # tile centre repeated for each pixel
                doys = meta["year_doy"][0, :, 1].long()                          # day of year per month (first tile)
                f = self.encoder(px, pv, latlon, self.start_month, doys)         # [B x 16,384, 128]
                f = f.reshape(b, h, w, -1).permute(0, 3, 1, 2)                   # back to a map [B, 128, 128, 128]
            return self.head(self.pyramid(f.float()))
        valid = ~torch.isnan(x).any(2)                                      # [B, T, H, W] observed pixel / month
        # standardise: (x - mean) / std per band; a missing value becomes 0 = the band's mean, a neutral value.
        # For Prithvi / Clay / TerraMind the L-TAE mask below additionally down-weights such months.
        x = torch.nan_to_num((x[:, :, self.bands] - self.mean) / self.std, nan=0.0)   # encoder bands, standardised
        if self.name == "agrifm":
            with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
                feats = self.encoder(x)["features_list"]
            feats = sorted(feats, key=lambda f: -f.shape[-1])             # largest map first (fine to coarse)
            logits = self.head([f.float() for f in feats])               # [B, 2, size of the finest map]
        else:
            with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):   # no gradients in the encoder
                # Patch features per month: x [B, T, C, H, W] normalised -> f [B, T, D, n, n] (n = 128 / patch size).
                # Prithvi / TerraMind: n = 8, Clay: n = 16. D = 1,024 (Prithvi, Clay) or 768 (TerraMind).
                # The encoders return a list of patch vectors ("tokens") per image; the reshape puts them back on
                # the n x n grid of patch positions, and the permute moves D in front of the grid, as a map expects.
                b, t, c, h, w = x.shape
                n = h // self.patch
                if self.name == "prithvi":                               # 4 months per pass: 3 passes for 12 months
                    frames = self.mod.FRAMES_PER_PASS
                    out = []
                    for f0 in range(0, t, frames):
                        clip = x[:, f0:f0 + frames].transpose(1, 2)                 # [B, C, T', H, W]
                        kw = {}
                        if self.mod.USE_COORDS:                                  # dates and tile centre as extra input
                            kw = {"temporal_coords": meta["year_doy"][:, f0:f0 + frames].to(x.device),
                                  "location_coords": meta["latlon"].to(x.device)}
                        tok = self.encoder.forward_features(clip, **kw)[-1][:, 1:, :]   # last block, no class token
                        # tok [B, 4 x 8 x 8 = 256 tokens, 1,024] -> [B, 4 months, 8, 8, 1,024]
                        out.append(tok.reshape(b, clip.shape[2], n, n, -1))
                    # 3 clips joined along the months: [B, 12, 8, 8, 1,024] -> permute -> [B, 12, 1,024, 8, 8]
                    f = torch.cat(out, 1).permute(0, 1, 4, 2, 3)
                elif self.name == "terramind":                                   # each month on its own
                    # the 12 months of the B tiles are treated as B x 12 separate images; [-1] = last block's output
                    tok = self.encoder({"S2L2A": x.reshape(b * t, c, h, w)})[-1]   # [B x 12, 64 tokens, 768]
                    f = tok.reshape(b, t, n, n, -1).permute(0, 1, 4, 2, 3)      # [B, 12, 768, 8, 8]
                else:
                    # clay: each month on its own, with its week, the time of day, the location, pixel size and
                    # wavelengths. Clay's time and location inputs are sin / cos pairs, so that week 52 is close to
                    # week 1 (a circle)
                    week = meta["week"].to(x.device) * 2 * math.pi / 52
                    hour = torch.full_like(week, 11 * 2 * math.pi / 24)  # fixed 11:00 for every month (a composite)
                    times = torch.stack([week.sin(), week.cos(), hour.sin(), hour.cos()], -1).reshape(b * t, 4)
                    lat, lon = torch.deg2rad(meta["latlon"][:, 0]), torch.deg2rad(meta["latlon"][:, 1])
                    ll = torch.stack([lat.sin(), lat.cos(), lon.sin(), lon.cos()], -1).to(x.device)
                    # Clay's input dictionary; the 12 months of the B tiles are B x 12 separate images, so the
                    # location is repeated 12 times per tile (repeat_interleave) to match
                    datacube = {"pixels": x.reshape(b * t, c, h, w), "time": times.float(),
                                "latlon": ll.repeat_interleave(t, 0).float(),
                                "gsd": torch.tensor(self.mod.GSD_M, device=x.device),
                                "waves": torch.tensor(self.mod.WAVES, device=x.device)}
                    tokens, kept, _, _ = self.encoder(datacube)                      # tokens [B x 12, 1 + 256, 1,024]
                    patches = tokens[:, 1:, :]                           # class token dropped: [B x 12, 256, 1,024]
                    # kept = grid position of each returned patch; scatter writes every patch back to its position
                    # (with mask_ratio 0 all patches are kept, so this only guarantees the grid order)
                    grid = torch.zeros_like(patches).scatter(1, kept.long().unsqueeze(-1).expand_as(patches), patches)
                    f = grid.reshape(b, t, n, n, -1).permute(0, 1, 4, 2, 3)      # [B, 12, 1,024, 16, 16]
            b, t, d, n, _ = f.shape
            # max pooling over each patch: a month counts as observed in a patch if any of its pixels is
            pv = F.adaptive_max_pool2d(valid.float(), n) > 0                # [B, T, n, n] month observed in patch
            # f [B, 12, D, n, n] -> [B, n, n, 12, D] -> [B x n x n, 12, D]: each patch position becomes one series
            seq = f.float().permute(0, 3, 4, 1, 2).reshape(b * n * n, t, d)   # one 12-month series per patch
            mask = pv.permute(0, 2, 3, 1).reshape(b * n * n, t)          # [B x n x n, 12]
            mask = mask | ~mask.any(1, keepdim=True)                     # a patch never observed: use all months
            z, _ = self.ltae(seq, mask)                                  # [b * n * n, 256]
            z = z.reshape(b, n, n, -1).permute(0, 3, 1, 2)              # back to a map [B, 256, n, n]
            logits = self.head(self.pyramid(z))                          # [B, 2, 4n, 4n] (32 x 32 for Prithvi)
        # bilinear interpolation: smooth upsampling of the class scores to one score pair per 10 m pixel
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)   # -> 128 x 128


# =====================================================================================================================
# PREDICTION (used after every training epoch on the validation fold, and once on the test fold)
# =====================================================================================================================
def cpu_copy(obj):
    """Deep copy of a (nested) state dict with every tensor on the CPU. A state dict is the model's (or
    optimiser's) set of named weight tensors; a copy on the CPU does not take GPU memory."""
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
    @torch.no_grad(): no gradients are recorded during prediction (faster, less memory). The whole pass is
    simply repeated if a data-loading worker crashes, since prediction changes nothing in the model."""
    model.eval()                                                         # no dropout
    table = ds.table
    for attempt in range(LOADER_RETRIES + 1):
        rows, probs = [], []
        try:
            for x, _, meta, ids in loader(ds, BATCH, False):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    # softmax over the 2 class scores of each pixel -> probabilities that sum to 1
                    p = torch.softmax(model(x.to(DEVICE), meta).float(), 1).cpu().numpy()   # [B, 2, 128, 128]
                for j, i in enumerate(ids):                              # for each tile of the batch
                    idx = table.groups[ds.tiles[i]]                      # its labelled pixels
                    idx = idx[np.isin(ds.fold[idx], pixel_folds)]        # of the folds asked for
                    rows.append(idx)
                    probs.append(p[j][:, ds.rows[idx], ds.cols[idx]].T)  # probabilities at their (row, col)
                    # p[j] [2, 128, 128] indexed at the k labelled pixels -> [2, k] -> .T -> [k, 2]
            return np.concatenate(rows), np.concatenate(probs)
        except RuntimeError as e:             # the prediction has no state: simply run it again
            if attempt == LOADER_RETRIES or not loader_failed(e):
                raise
            print(f"    WARNING prediction: data loader failed ({str(e).splitlines()[0][:150]}); "
                  f"retry {attempt + 1}/{LOADER_RETRIES}", flush=True)


# =====================================================================================================================
# METRICS (used for the validation fold after every epoch and for the final scores)
# =====================================================================================================================
# Scores of the out-of-fold predictions, identical in every experiment so the numbers can be compared. Every metric
# is computed from a 2 x 2 confusion matrix.
def metrics_from_confusion(cm_pix):
    """cm_pix: 2 x 2 pixel confusion (rows = true class, columns = predicted class). Returns macro-F1 (headline),
    overall accuracy and F1 / precision / recall per class.
    F1 = 2 TP / (2 TP + FP + FN) per class; macro-F1 = mean of the F1 of irrigated and rainfed, so the small
    rainfed class counts as much as the large irrigated class (overall accuracy is dominated by irrigated)."""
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
    """One 2 x 2 confusion matrix per 20 km block: [n_blocks, 2, 2]. oof: table with block_id, label and pred.
    Computed once, so that each bootstrap draw only needs to add up block matrices instead of re-counting pixels."""
    pos = {b: i for i, b in enumerate(blocks)}                           # block id -> index 0 ... n_blocks - 1
    cm_pix = np.zeros((len(blocks), N_CLASSES, N_CLASSES))
    bi = oof["block_id"].map(pos).to_numpy()
    np.add.at(cm_pix, (bi, oof["label"].to_numpy() - 1, oof["pred"].to_numpy() - 1), 1)   # count every pixel
    return cm_pix


# =====================================================================================================================
# MAIN: the experiment
# =====================================================================================================================
# Runs the whole 5-fold spatial cross-validation for the chosen ENCODER and saves the results. It must stay under
# `if __name__ == "__main__":`: the DataLoader's worker processes import this file and must not run it again.
if __name__ == "__main__":
    # settings saved with the results (run_config.json)
    settings = {"experiment": "E04", "encoder": ENCODER, "frozen": True,
                "temporal_head": "ltae" if ENCODER in ("prithvi", "clay", "terramind") else "none",
                "decoder": "UPerNet"}

    # ---- STEP 1. Output folder and log ------------------------------------------------------------------------------
    # Output folder experiments/E04_frozen_geofm/results/<region>/<encoder>/ (results_quick/ for a quick test).
    out_dir = EXP_DIR / ("results_quick" if QUICK_TEST else "results") / REGION / ENCODER
    out_dir.mkdir(parents=True, exist_ok=True)
    # Messages go to the screen and to run.log.
    log = logging.getLogger(str(out_dir))
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(out_dir / "run.log", mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)

    # ---- STEP 2. Labelled pixels, grouped by tile -------------------------------------------------------------------
    # Reads the reference pixels (irrigated / rainfed labels from the field parcels) of every agricultural year into
    # one table: the same labelled pixels as E01 / E02. Each pixel already carries its spatial fold, its 20 km block
    # (for the bootstrap) and its tile and position in the tile; these place the labels on the 128 x 128 tiles.
    # The pixel files come from data_training_prep/06_make_pixel_samples.py, one folder per agricultural year.
    # df = pixel table (one row per labelled pixel), X = pixel series [N, 12 months, 19 bands] int16, info = band
    # names, nodata value and the first month of the year (start_month). Pixels without a fold or with a label other
    # than 1 / 2 are dropped. In E04 X is not used by the model (it reads the tiles instead); it is loaded so the
    # pixel set is exactly that of E01-E03.
    dfs, xs, info = [], [], None
    for season in SEASONS[REGION]:                                       # e.g. "2023/24", then "2024/25"
        d = ROOT / "outputs" / REGION / "data_training_prep" / "04_pixel_samples" / season.replace("/", "-")
        if not (d / "pixels.parquet").exists():
            raise SystemExit(f"{d}/pixels.parquet not found: run data_training_prep/06_make_pixel_samples.py "
                             f"for {REGION} {season} first")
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
    df["parcel_key"] = df["season"] + "|" + df["parcel_id"].astype(str)  # unique parcel id across the years
    if QUICK_TEST:                                                       # quick test: a few tiles per fold
        # QUICK_TILES // 5 = 12 random tiles per fold; only their pixels are kept (checks the code, not a result)
        rng = np.random.default_rng(SEED)
        keep = []
        for f in range(5):
            t = df.loc[df["fold"] == f, "tile_id"].unique()
            keep += list(rng.choice(t, min(QUICK_TILES // 5, len(t)), replace=False))
        sel = df["tile_id"].isin(keep).to_numpy()
        df, X = df[sel].reset_index(drop=True), X[sel]
    table = TileTable(df, info["start_month"])                           # tile_id -> rows of df
    y, folds = df["label"].to_numpy(), df["fold"].to_numpy()
    log.info(f"{settings['experiment']} {REGION} {ENCODER}: {len(df):,} pixels in {len(table.groups):,} tiles, "
             f"device {DEVICE}")

    # ---- STEP 3. 5-fold spatial cross-validation --------------------------------------------------------------------
    # The folds are groups of 20 km blocks, so a test pixel is never next to a training pixel (neighbouring pixels
    # are alike and would make the score too optimistic). Round k tests fold k, validates on fold k+1 and trains on
    # the other 3; over 5 rounds every fold is tested once (the fold rotation of the PASTIS benchmark, Garnot &
    # Landrieu 2021). Example, round 0: train [2, 3, 4], validation 1, test 0.
    # In each round and for each seed: build a new model, train it on the tiles of the training folds, stop on the
    # validation fold, predict the tiles of the test fold. The test probabilities of the seeds are averaged; after
    # 5 rounds every labelled pixel has an out-of-fold prediction.
    proba = np.zeros((len(df), N_CLASSES), dtype=np.float32)             # filled fold by fold (out-of-fold)
    history = []                                                         # one row per round, seed and epoch
    for k in range(N_FOLDS):                                             # 5 rounds
        val_f = (k + 1) % N_FOLDS                                        # % wraps around: round 4 validates on fold 0
        train_f = [f for f in range(N_FOLDS) if f not in (k, val_f)]
        test_f = k

        # -- 3a. Datasets of this round
        # Each dataset holds the tiles that contain labels of its folds; a tile can appear in two datasets (it
        # crosses a fold border), but its target map only ever shows the labels of the dataset's own folds.
        tr_rows = np.flatnonzero(np.isin(folds, train_f))                # labelled training pixels
        train_ds = TileDataset(table, table.tiles_with(train_f), train_f, augment=True)   # their tiles, augmented
        val_ds = TileDataset(table, table.tiles_with([val_f]), [val_f])
        test_ds = TileDataset(table, table.tiles_with([test_f]), [test_f])

        # -- 3b. Class weights from the training pixels of this round
        # Loss weight per class, inversely proportional to its pixel count, mean 1: N / (2 * N_class).
        # With 89% irrigated pixels: irrigated ~0.56, rainfed ~4.4, so a wrong rainfed pixel costs ~8x more.
        # Without weights the model could reach 89% accuracy by calling every pixel irrigated.
        # w = [weight irrigated, weight rainfed]
        counts = np.array([(y[tr_rows] == c).sum() for c in CLASSES], dtype=float)
        w = np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0.0)
        log.info(f"  round {k + 1}: tiles train {len(train_ds):,} | val {len(val_ds):,} | test {len(test_ds):,}")

        # -- 3c. For each seed: new model, training, prediction of the test fold
        acc = np.zeros((len(df), N_CLASSES), dtype=np.float32)          # sum of the seeds' test probabilities
        for s in range(N_SEEDS):                                         # 3 trainings with different initial weights
            sd = SEED + 1000 * s
            torch.manual_seed(sd)                                        # initial weights of the trained parts
            # A new model for this round / seed: a copy of the frozen encoder and a newly initialised head.
            model = GeoFMSegmenter(ENCODER)

            # Training. Masked, class-weighted cross-entropy: the loss is computed only at the labelled training
            # pixels of each tile (target -1 elsewhere). Early stopping on the validation pixels' macro-F1; the best
            # epoch is kept. Logged per epoch: training loss, validation loss (the same weighted cross-entropy),
            # validation macro-F1 and rainfed F1. Early stopping is needed because the head would otherwise keep
            # fitting the training folds ever more closely and generalise worse; the validation fold is a separate
            # area that shows when this begins.
            torch.manual_seed(sd)
            np.random.seed(sd)                                           # flips / rotations of the training tiles
            model = model.to(DEVICE)
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]   # only the weights that learn
            enc = [p for n, p in named if n.startswith("encoder.")]
            head = [p for n, p in named if not n.startswith("encoder.")]
            log.info(f"    trainable parameters: {sum(p.numel() for _, p in named) / 1e6:.2f} M "
                     f"(encoder {sum(p.numel() for p in enc) / 1e6:.2f} M, "
                     f"head {sum(p.numel() for p in head) / 1e6:.2f} M)")
            # AdamW: the optimiser that updates the weights from their gradients (Adam with weight decay); it only
            # receives the head's weights, so the encoder is not touched even in principle
            opt = torch.optim.AdamW([{"params": head, "lr": LR}], weight_decay=WEIGHT_DECAY)
            trainable = {n for n, _ in named}
            # cross-entropy = -log(probability given to the true class), here multiplied by the class weight;
            # pixels with target -1 (not labelled, or of another fold) are skipped
            loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE),
                                          ignore_index=-1)               # -1 = unlabelled pixel: no loss
            y_all = train_ds.labels
            best, best_state, wait, hist = -1.0, None, 0, []             # hist: one row per epoch of this training

            # One epoch = one pass over all training tiles, then one scoring of the validation fold.
            # Example of early stopping with PATIENCE 8: best macro-F1 at epoch 12, no better value in epochs 13-20
            # -> training stops after epoch 20 and the weights of epoch 12 are restored.
            for epoch in range(1, EPOCHS + 1):
                t0 = time.time()
                # state at the start of the epoch, so an epoch broken by a crashed loader worker is redone from the
                # same point (the frozen encoder weights are left out of the snapshot: they never change)
                snap = (cpu_copy({k_: v for k_, v in model.state_dict().items()
                                  if not k_.startswith("encoder.") or k_ in trainable}),
                        cpu_copy(opt.state_dict()), torch.get_rng_state())
                for attempt in range(LOADER_RETRIES + 1):
                    try:
                        # one pass over all training tiles; losses = the loss of every batch
                        model.train()                                    # training mode (dropout on in the head)
                        losses = []
                        for x, target, meta, _ in loader(train_ds, BATCH, True):   # batches of BATCH tiles, shuffled
                            if (target >= 0).sum() == 0:
                                continue                                 # no labelled pixel in the batch
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):   # bfloat16 on the GPU
                                logits = model(x.to(DEVICE), meta)       # [B, 2, 128, 128] class scores per pixel
                            # loss over all labelled pixels of the B tiles: scores [B, 2, 128, 128] against
                            # targets [B, 128, 128]
                            loss = loss_fn(logits.float(), target.to(DEVICE))   # only at the labelled pixels
                            # the 3 standard PyTorch steps: clear the old gradients, compute new ones, update weights
                            opt.zero_grad()
                            loss.backward()                              # gradients flow back to the trained parts
                            opt.step()
                            losses.append(loss.item())                   # .item(): the loss as a plain number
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
                # validation pixels after this epoch
                rows, p = predict_tiles(model, val_ds, [val_f])
                yv = y_all[rows] - 1                                     # true class 0 / 1
                pred = p.argmax(1)                                       # predicted class = larger probability
                cm = np.zeros((N_CLASSES, N_CLASSES))
                np.add.at(cm, (yv, pred), 1)                             # count each (true, predicted) pair
                m = metrics_from_confusion(cm)
                f1, rain_f1 = m["macro_f1"], m["f1_rainfed"]
                # p[np.arange(n), yv]: for every pixel the probability of its true class; clip avoids log(0)
                nll = -np.log(np.clip(p[np.arange(len(yv)), yv], 1e-7, 1.0))      # same weighted loss as in training
                val_loss = float((w[yv] * nll).sum() / w[yv].sum())     # weighted mean, as CrossEntropyLoss does
                hist.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_loss": val_loss,
                             "val_macro_f1": float(f1), "val_f1_rainfed": float(rain_f1),
                             "seconds": round(time.time() - t0), "seconds_train": round(t_train)})
                if f1 > best:                                            # better than every earlier epoch: keep it
                    best, wait = f1, 0
                    best_state = {k_: v.detach().to("cpu", copy=True) for k_, v in model.state_dict().items()
                                  if not k_.startswith("encoder.") or k_ in trainable}
                else:
                    wait += 1
                log.info(f"    epoch {epoch:3d} loss {np.mean(losses):.4f} val loss {val_loss:.4f} "
                         f"val macro-F1 {f1:.4f} rainfed F1 {rain_f1:.4f} ({time.time() - t0:.0f}s)"
                         f"{' *' if wait == 0 else ''}")
                if wait >= PATIENCE:                                     # no improvement for PATIENCE epochs: stop
                    break
            # strict=False: best_state holds only the head weights; the encoder keeps its (unchanged) pretrained weights
            model.load_state_dict(best_state, strict=False)              # back to the best epoch
            history += [dict(h, round=k + 1, seed=sd) for h in hist]

            # Prediction of the test pixels of this round
            rows, p = predict_tiles(model, test_ds, [test_f])
            acc[rows] += p
            # free the GPU memory before the next seed (model, optimiser and the lists of its weights)
            del model, opt, loss_fn, named, enc, head
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        te = np.flatnonzero(folds == test_f)
        proba[te] = acc[te] / N_SEEDS                                    # mean over the seeds
        # e.g. seeds give p_rainfed 0.62, 0.48, 0.55 -> 0.55; averaging smooths out the luck of one initialisation

    # ---- STEP 4. Results: out-of-fold predictions, scores with confidence intervals, figure, settings ---------------
    settings = dict(settings, region=REGION, lr=LR, weight_decay=WEIGHT_DECAY, batch=BATCH, epochs=EPOCHS,
                    patience=PATIENCE, n_seeds=N_SEEDS, tiles=len(table.groups))
    # Out-of-fold predictions: proba [N, 2] in the order of df -> oof_predictions.parquet
    oof = df[["season", "sample_idx", "label", "parcel_key", "parcel_id", "fold", "block_id", "zone", "tile_id",
              "x", "y"]].copy()
    for i, c in enumerate(CLASSES):
        oof[f"p_{CLASS_NAMES[c]}"] = proba[:, i].astype(np.float32)     # p_irrigated, p_rainfed
    oof["pred"] = np.array(CLASSES)[proba.argmax(1)]                     # predicted class = the larger probability
    oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)

    # Point estimates and 95% CI -> metrics.csv. The 95% confidence intervals come from a block bootstrap: pixels of
    # one 20 km block are not independent (pixel resampling would give too narrow CIs), so each draw picks n_blocks
    # whole blocks with replacement and sums their confusion matrices. One row per metric: value, ci_low (2.5%
    # quantile of the draws), ci_high (97.5%).
    n_boot = 100 if QUICK_TEST else N_BOOT
    blocks = sorted(oof["block_id"].unique(), key=str)
    cm_pix = block_confusions(oof, blocks)
    point = metrics_from_confusion(cm_pix.sum(0))                        # all pixels together
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.stack([np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
                      for _ in range(n_boot)])                           # [n_boot, n_blocks]: times each block is drawn
    # tensordot(w, cm_pix, 1): sum over blocks of (times drawn x block matrix) -> one 2 x 2 matrix per draw
    boot = pd.DataFrame([metrics_from_confusion(np.tensordot(w, cm_pix, 1)) for w in draws])
    rows = [{"metric": k, "value": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
            for k, v in point.items()]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)

    # Point estimates per agricultural year and per zone (no confidence intervals) -> metrics_by_group.csv; shows
    # whether the model works equally well in both years and in every zone. Pixels without a zone are skipped.
    rows = []
    for col in ["season", "zone"]:
        for value, g in oof.groupby(col):
            if col == "zone" and value == "":
                continue
            blocks = sorted(g["block_id"].unique(), key=str)
            m = metrics_from_confusion(block_confusions(g, blocks).sum(0))
            rows.append({"group": col, "value": value, "pixels": len(g), **m})
    pd.DataFrame(rows).to_csv(out_dir / "metrics_by_group.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    # Confusion matrix figure -> confusion.png: each cell shows the share of the true class (row) and the pixel
    # count. The diagonal shares are the recall of irrigated and rainfed.
    import matplotlib
    matplotlib.use("Agg")                                                # draw to file only (no screen on the cluster)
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
    fig.savefig(out_dir / "confusion.png", dpi=150)
    plt.close(fig)

    # Settings of the run with the code version (git commit) -> run_config.json
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "experiments"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        commit = commit + (" (uncommitted changes)" if dirty else "")
    except OSError:
        commit = ""
    (out_dir / "run_config.json").write_text(json.dumps({
        **settings, "git_commit": commit, "finished": time.strftime("%Y-%m-%d %H:%M"),
        "machine": platform.node(), "pixels": len(oof), "quick": QUICK_TEST}, indent=2, default=str))
    m = metrics.set_index("metric")
    for k in ["macro_f1", "f1_rainfed"]:
        log.info(f"{k}: {m.loc[k, 'value']:.3f} [{m.loc[k, 'ci_low']:.3f}, {m.loc[k, 'ci_high']:.3f}]")
    log.info(f"Saved {out_dir}")
